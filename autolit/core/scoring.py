"""最後排序的計分與新舊版本交錯。篩選與迭代共用，確保回測和正式推薦用同一套算法。"""

from __future__ import annotations

import json
import random
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from autolit.core.db import Database


class RankerParams(BaseModel):
    """ranker_versions.params 的內容。"""

    model_config = ConfigDict(extra="forbid")

    novelty_weight: float = Field(default=0.5, ge=0, le=1)  # 其餘權重給延伸空間
    preference_weight: float = Field(default=0.0, ge=0, le=1)  # 個人偏好占總分的比例


class RankerVersion(BaseModel):
    id: int
    params: RankerParams


def ranker_version(db: Database, status: str) -> RankerVersion | None:
    """讀取 active 或 candidate 版本。"""
    row = db.one(
        "SELECT id, params FROM ranker_versions WHERE status = ? ORDER BY id DESC LIMIT 1",
        (status,),
    )
    if not row:
        return None
    return RankerVersion(id=row["id"], params=RankerParams(**json.loads(row["params"])))


def percentiles(values: dict[int, float]) -> dict[int, float]:
    """換算成 0 到 1 的名次，1 最好。同分者取平均名次。"""
    if len(values) < 2:
        return dict.fromkeys(values, 0.5)
    ordered = sorted(values.values())
    first: dict[float, int] = {}
    last: dict[float, int] = {}
    for index, value in enumerate(ordered):
        first.setdefault(value, index)
        last[value] = index
    top = len(ordered) - 1
    return {key: (first[v] + last[v]) / 2 / top for key, v in values.items()}


def final_scores(
    evaluations: dict[int, dict[str, Any]],
    params: RankerParams,
    preference: dict[int, float] | None = None,
) -> dict[int, float]:
    """合併新穎、延伸空間與個人偏好。

    evaluations 是 paper_id 對應到 evaluations.result，需含 novelty 與 extension。
    沒有偏好分數的論文以中間名次計算。
    """
    novelty = percentiles({k: float(v["novelty"]) for k, v in evaluations.items()})
    extension = percentiles({k: float(v["extension"]) for k, v in evaluations.items()})
    known = {k: v for k, v in (preference or {}).items() if k in evaluations}
    liked = percentiles(known)
    weight = params.preference_weight if known else 0.0
    return {
        k: (1 - weight)
        * (params.novelty_weight * novelty[k] + (1 - params.novelty_weight) * extension[k])
        + weight * liked.get(k, 0.5)
        for k in evaluations
    }


def interleave(
    active: list[int], candidate: list[int], limit: int, seed: int
) -> list[tuple[int, str]]:
    """讓新舊版本輪流選文，回傳 (paper_id, 來源)。

    來源是 active、candidate 或 both。both 代表兩版前段都有這篇，不列入勝負比較。
    seed 請用 run_id，續跑時才會得到相同結果。
    """
    rng = random.Random(seed)
    orders = {"active": list(active), "candidate": list(candidate)}
    tops = {name: set(order[:limit]) for name, order in orders.items()}
    chosen: dict[int, str] = {}
    while len(chosen) < limit:
        before = len(chosen)
        for name in rng.sample(["active", "candidate"], 2):
            pick = next((p for p in orders[name] if p not in chosen), None)
            if pick is not None and len(chosen) < limit:
                shared = pick in tops["active"] and pick in tops["candidate"]
                chosen[pick] = "both" if shared else name
        if len(chosen) == before:
            break
    return list(chosen.items())
