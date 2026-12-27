"""校準抽樣：混合高分、門檻附近與一般候選，讓標記能看出排序好壞。"""

from __future__ import annotations

import json
import random

from autolit.core import Database, Settings
from autolit.ranking.errors import RankingError
from autolit.ranking.params import active_version, load_params
from autolit.ranking.prefilter import candidate_pool, rank_pool

_SEED = 20261228


def sample(db: Database, settings: Settings, n: int) -> list[int]:
    if existing := _existing(db):
        return existing
    pool = candidate_pool(db, settings, include_recommended=True)
    if len(pool) < n:
        raise RankingError(f"候選論文只有 {len(pool)} 篇，不足以抽出 {n} 篇，請先抓取更多論文")
    ranked = [pid for pid, _ in rank_pool(db, settings, load_params(db, active_version(db)), pool)]
    order, threshold = _order_by_evaluation(db, settings, ranked)

    rng = random.Random(_SEED)
    high_count, boundary_count = round(n * 0.4), round(n * 0.3)
    high = order[:high_count]
    rest = list(enumerate(order))[high_count:]
    nearest = sorted(rest, key=lambda item: (abs(item[0] - threshold), item[0]))
    boundary = [pid for _, pid in nearest[:boundary_count]]
    others = [pid for _, pid in nearest[boundary_count:]]
    general = rng.sample(others, n - len(high) - len(boundary))

    items = [(pid, "high") for pid in high]
    items += [(pid, "boundary") for pid in boundary]
    items += [(pid, "general") for pid in general]
    rng.shuffle(items)  # 不讓使用者從順序看出系統評價
    with db.tx():
        # 取得寫入鎖後再確認，避免兩個頁面同時抽樣。
        if not _existing(db):
            for position, (pid, stratum) in enumerate(items, start=1):
                db.execute(
                    "INSERT INTO calibration_items (paper_id, position, stratum) VALUES (?, ?, ?)",
                    (pid, position, stratum),
                )
    return _existing(db)


def _existing(db: Database) -> list[int]:
    return [
        r["paper_id"] for r in db.all("SELECT paper_id FROM calibration_items ORDER BY position")
    ]


def _order_by_evaluation(
    db: Database, settings: Settings, ranked: list[int]
) -> tuple[list[int], int]:
    """已有摘要評估時，高分以評估結果為準；否則只用初篩名次。回傳排序與門檻位置。"""
    latest: dict[int, dict] = {}
    for row in db.all(
        "SELECT paper_id, result FROM evaluations WHERE stage = 'abstract' ORDER BY id"
    ):
        latest[row["paper_id"]] = json.loads(row["result"])
    evaluated = [pid for pid in ranked if pid in latest]
    if not evaluated:
        return ranked, min(settings.funnel.prefilter, len(ranked))

    def passes(pid: int) -> bool:
        return latest[pid]["relevance"] >= settings.funnel.min_relevance

    def quality(pid: int) -> int:
        return latest[pid]["novelty"] + latest[pid]["extension"]

    passed = sorted(filter(passes, evaluated), key=lambda pid: -quality(pid))
    below = sorted(
        (pid for pid in evaluated if not passes(pid)), key=lambda pid: -latest[pid]["relevance"]
    )
    return passed + below + [pid for pid in ranked if pid not in latest], len(passed)
