"""最後選文：多樣性限制、探索名額與新舊版本交錯。只有計算，不碰資料庫。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from autolit.core import interleave
from autolit.core.settings import Funnel

# qwen3-embedding:0.6b 實測：初篩前 200 名的兩兩相似度，99.9% 低於 0.83。
RECENT_SIMILARITY = 0.85


@dataclass
class Candidate:
    paper_id: int
    topic: str
    authors: list[str]
    vector: np.ndarray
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
    recent: list[np.ndarray],
    *,
    challenger: list[int] | None = None,
    seed: int = 0,
) -> Selection:
    """active 與 challenger 是新舊版本各自由高到低的排序。"""
    out = Selection()
    repeated = {
        pid
        for pid, c in candidates.items()
        if any(float(c.vector @ old) > RECENT_SIMILARITY for old in recent)
    }
    out.rejected.update(dict.fromkeys(repeated, "與近 8 週推薦過度相似"))
    active = [pid for pid in active if pid not in repeated]
    ranked_slots = limit - min(funnel.explore, limit // 2)

    if challenger is None:
        kept, blocked = _limit(candidates, active, funnel, ranked_slots)
        out.picked = [Pick(pid, "ranked", "active") for pid in kept]
        out.rejected.update(blocked)
    else:
        challenger = [pid for pid in challenger if pid not in repeated]
        out.picked = _interleaved(candidates, active, challenger, funnel, ranked_slots, seed)

    # 探索只看排名在前段的論文，優先選還沒出現的主題群與離主題較遠者。
    chosen = [p.paper_id for p in out.picked]
    seen_topics = {candidates[pid].topic for pid in chosen}
    rest = [pid for pid in active if pid not in chosen][: limit * 2]
    middle = np.median([candidates[pid].topic_similarity for pid in active]) if active else 0
    rest.sort(
        key=lambda pid: (
            candidates[pid].topic in seen_topics,
            candidates[pid].topic_similarity > middle,
        )
    )
    explore, blocked = _limit(candidates, rest, funnel, limit - len(chosen), chosen)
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


def _limit(
    candidates: dict[int, Candidate],
    order: Iterable[int],
    funnel: Funnel,
    count: int,
    already: Iterable[int] = (),
) -> tuple[list[int], dict[int, str]]:
    """依序取 count 篇，略過超過主題或團隊上限的論文。回傳入選者與略過原因。"""
    chosen = [candidates[pid] for pid in already]
    kept: list[int] = []
    blocked: dict[int, str] = {}
    for pid in order:
        if len(kept) >= count:
            break
        candidate = candidates[pid]
        if sum(c.topic == candidate.topic for c in chosen) >= funnel.max_per_topic:
            blocked[pid] = "同主題群已達上限"
        elif sum(_same_team(candidate, c) for c in chosen) >= funnel.max_per_team:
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
) -> list[Pick]:
    """兩版各自套用上限後輪流選文。合併後若超過上限，移除該篇再重選。"""
    dropped: set[int] = set()
    while True:
        orders = [
            _limit(candidates, [p for p in order if p not in dropped], funnel, len(order))[0]
            for order in (active, challenger)
        ]
        mixed = interleave(*orders, count, seed)
        _, blocked = _limit(candidates, [pid for pid, _ in mixed], funnel, count)
        if not blocked:
            return [Pick(pid, "ranked", source) for pid, source in mixed]
        dropped.add(next(iter(blocked)))
