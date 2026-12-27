"""最後選文：多樣性限制、探索名額與新舊版本交錯。只有計算，不碰資料庫。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from autolit.core import interleave
from autolit.core.settings import Funnel


@dataclass
class Candidate:
    paper_id: int
    topic: str
    authors: list[str]
    topic_similarity: float


@dataclass
class Pick:
    paper_id: int
    slot: str  # ranked 或 explore
    source: str | None  # active、candidate、both；探索與補位為 None


@dataclass
class Selection:
    picked: list[Pick] = field(default_factory=list)
    rejected: dict[int, str] = field(default_factory=dict)
    relaxed: int = 0  # 因候選不足而放寬主題或團隊上限的篇數


def select(
    candidates: dict[int, Candidate],
    active: list[int],
    funnel: Funnel,
    limit: int,
    *,
    challenger: list[int] | None = None,
    seed: int = 0,
    recent: list[Candidate] | None = None,
) -> Selection:
    """active 與 challenger 是新舊版本各自由高到低的排序。recent 是也要計入多樣性上限的近期推薦。"""
    out = Selection()
    recent = recent or []
    ranked_slots = limit - min(funnel.explore, limit // 2)

    if challenger is None:
        kept, blocked = _limit(candidates, active, funnel, ranked_slots, recent)
        out.picked = [Pick(pid, "ranked", "active") for pid in kept]
        out.rejected.update(blocked)
    else:
        out.picked = _interleaved(
            candidates, active, challenger, funnel, ranked_slots, seed, recent
        )

    # 探索只看排名在前段的論文，優先選還沒出現的主題群與離主題較遠者。
    chosen = [p.paper_id for p in out.picked]
    before = recent + [candidates[pid] for pid in chosen]
    seen_topics = {c.topic for c in before}
    rest = [pid for pid in active if pid not in chosen][: limit * 2]
    middle = np.median([candidates[pid].topic_similarity for pid in active]) if active else 0
    rest.sort(
        key=lambda pid: (
            candidates[pid].topic in seen_topics,
            candidates[pid].topic_similarity > middle,
        )
    )
    explore, blocked = _limit(candidates, rest, funnel, limit - len(chosen), before)
    # 候選不足時可能連排序名額都沒填滿，探索仍不超過原定名額。
    explore = explore[: limit - ranked_slots]
    out.rejected.update(blocked)

    chosen += explore
    extra = [pid for pid in active if pid not in chosen][: limit - len(chosen)]
    out.relaxed = len(extra)
    out.picked += [Pick(pid, "ranked", None) for pid in extra]
    out.picked += [Pick(pid, "explore", None) for pid in explore]

    chosen_ids = {p.paper_id for p in out.picked}
    out.rejected = {
        pid: out.rejected.get(pid, f"排名未進前 {limit}")
        for pid in candidates
        if pid not in chosen_ids
    }
    return out


def shortlist(
    candidates: dict[int, Candidate], order: list[int], funnel: Funnel, count: int, scale: int = 1
) -> list[int]:
    """取前 count 篇並限制同類論文，後面的步驟才有足夠的多樣性。不足時依序補滿。"""
    kept, _ = _limit(candidates, order, funnel, count, scale=scale)
    return kept + [pid for pid in order if pid not in kept][: count - len(kept)]


def _limit(
    candidates: dict[int, Candidate],
    order: Iterable[int],
    funnel: Funnel,
    count: int,
    already: Iterable[Candidate] = (),
    scale: int = 1,
) -> tuple[list[int], dict[int, str]]:
    """依序取 count 篇，略過超過主題或團隊上限的論文。回傳入選者與略過原因。"""
    chosen = list(already)
    kept: list[int] = []
    blocked: dict[int, str] = {}
    for pid in order:
        if len(kept) >= count:
            break
        candidate = candidates[pid]
        if sum(c.topic == candidate.topic for c in chosen) >= funnel.max_per_topic * scale:
            blocked[pid] = "同主題群已達上限"
        elif sum(_same_team(candidate, c) for c in chosen) >= funnel.max_per_team * scale:
            blocked[pid] = "同團隊已達上限"
        else:
            chosen.append(candidate)
            kept.append(pid)
    return kept, blocked


def _same_team(a: Candidate, b: Candidate) -> bool:
    """有任何共同作者就視為同一團隊。"""
    return bool({n.casefold() for n in a.authors} & {n.casefold() for n in b.authors})


def _interleaved(
    candidates: dict[int, Candidate],
    active: list[int],
    challenger: list[int],
    funnel: Funnel,
    count: int,
    seed: int,
    recent: list[Candidate],
) -> list[Pick]:
    """兩版各自套用上限後輪流選文。合併後若超過上限，移除該篇再重選。"""
    dropped: set[int] = set()
    while True:
        orders = [
            _limit(candidates, [p for p in order if p not in dropped], funnel, len(order), recent)[
                0
            ]
            for order in (active, challenger)
        ]
        mixed = interleave(*orders, count, seed)
        _, blocked = _limit(candidates, [pid for pid, _ in mixed], funnel, count, recent)
        if not blocked:
            return [Pick(pid, "ranked", source) for pid, source in mixed]
        dropped.add(next(iter(blocked)))
