"""最後選文：等權合併、多樣性限制與探索名額。只有計算，不碰資料庫。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

from autolit.core.settings import Funnel

RECENT_SIMILARITY = 0.9


@dataclass
class Candidate:
    paper_id: int
    relevance: int
    novelty: int
    extension: int
    topic: str
    authors: list[str]
    vector: np.ndarray
    topic_similarity: float
    prefilter_score: float = 0.0
    score: float = 0.0


@dataclass
class Selection:
    picked: list[tuple[Candidate, str]] = field(default_factory=list)  # （論文, ranked 或 explore）
    rejected: dict[int, str] = field(default_factory=dict)
    relaxed: int = 0  # 因候選不足而放寬主題或團隊上限的篇數


def score_candidates(
    candidates: list[Candidate], novelty_weight: float = 1.0, extension_weight: float = 1.0
) -> list[Candidate]:
    """新穎與延伸空間各自排名再加權平均，分數介於 0 與 1。回傳由高到低的排序。"""
    if not candidates:
        return []
    novelty = _percentile([c.novelty for c in candidates])
    extension = _percentile([c.extension for c in candidates])
    total = (novelty_weight + extension_weight) or 1.0
    for i, candidate in enumerate(candidates):
        candidate.score = float(
            (novelty_weight * novelty[i] + extension_weight * extension[i]) / total
        )
    return sorted(
        candidates, key=lambda c: (-c.score, -c.relevance, -c.prefilter_score, c.paper_id)
    )


def _percentile(values: list[int]) -> np.ndarray:
    if len(values) == 1:
        return np.ones(1)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def select(
    ordered: list[Candidate], funnel: Funnel, limit: int, recent: list[np.ndarray]
) -> Selection:
    """ordered 必須已由高到低排序。"""
    out = Selection()
    available = []
    for candidate in ordered:
        if any(float(candidate.vector @ old) > RECENT_SIMILARITY for old in recent):
            out.rejected[candidate.paper_id] = "與近 8 週推薦過度相似"
        else:
            available.append(candidate)

    explore_slots = min(funnel.explore, limit // 2)
    _take(available, out, funnel, limit - explore_slots, "ranked")

    # 探索只看排名在前段的論文，優先選還沒出現的主題群與離主題較遠者。
    chosen = {c.paper_id for c, _ in out.picked}
    seen_topics = {c.topic for c, _ in out.picked}
    rest = [c for c in available if c.paper_id not in chosen][: limit * 2]
    middle = float(np.median([c.topic_similarity for c in available])) if available else 0.0
    rest.sort(key=lambda c: (c.topic in seen_topics, c.topic_similarity > middle, -c.score))
    _take(rest, out, funnel, limit, "explore")

    if len(out.picked) < limit:
        chosen = {c.paper_id for c, _ in out.picked}
        extra = [c for c in available if c.paper_id not in chosen][: limit - len(out.picked)]
        out.picked += [(c, "ranked") for c in extra]
        out.relaxed = len(extra)

    out.picked.sort(key=lambda item: (item[1] == "explore", -item[0].score))
    chosen = {c.paper_id for c, _ in out.picked}
    for candidate in available:
        if candidate.paper_id in chosen:
            out.rejected.pop(candidate.paper_id, None)
        else:
            out.rejected.setdefault(candidate.paper_id, f"排名未進前 {limit}")
    return out


def _take(
    candidates: list[Candidate], out: Selection, funnel: Funnel, until: int, slot: str
) -> None:
    for candidate in candidates:
        if len(out.picked) >= until:
            return
        picked = [c for c, _ in out.picked]
        if Counter(c.topic for c in picked)[candidate.topic] >= funnel.max_per_topic:
            out.rejected[candidate.paper_id] = "同主題群已達上限"
        elif _team_count(candidate, picked) >= funnel.max_per_team:
            out.rejected[candidate.paper_id] = "同團隊已達上限"
        else:
            out.picked.append((candidate, slot))


def _team_count(candidate: Candidate, picked: list[Candidate]) -> int:
    """有任何共同作者就視為同一團隊。"""
    names = {name.casefold() for name in candidate.authors}
    return sum(1 for c in picked if names & {name.casefold() for name in c.authors})
