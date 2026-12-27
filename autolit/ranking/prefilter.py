"""候選池與本地初篩。不呼叫訂閱模型。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

from autolit.core import Database, Settings
from autolit.ranking.embedding import paper_vectors, topic_similarity
from autolit.ranking.params import RankerParams

_RRF_K = 60


def candidate_pool(
    db: Database, settings: Settings, *, include_recommended: bool = False
) -> list[int]:
    """本週新論文，加上尚未推薦、也沒有標記過的已發表論文。"""
    last = db.one(
        "SELECT max(started_at) AS at FROM runs WHERE kind = 'recommend' AND status = 'done'"
    )["at"]
    today = datetime.now(UTC).date()
    # 上次執行後才公布的論文也要納入，漏跑幾週時不會遺失。
    base = min(today, date.fromisoformat(last[:10])) if last else today
    cutoff = (base - timedelta(days=settings.sources.since_days)).isoformat()
    rows = db.all(
        """
        SELECT id FROM papers p
        WHERE coalesce(abstract, '') <> ''
          AND (pub_status = 'published' OR substr(coalesce(published_at, created_at), 1, 10) >= :cutoff)
          AND NOT EXISTS (SELECT 1 FROM feedback f WHERE f.paper_id = p.id)
          AND (:all OR NOT EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id))
        ORDER BY id
        """,
        {"cutoff": cutoff, "all": int(include_recommended)},
    )
    return [row["id"] for row in rows]


def topic_terms(settings: Settings, params: RankerParams) -> list[str]:
    topics = settings.topics
    return list(dict.fromkeys([*topics.core_terms, *topics.adjacent_terms, *params.extra_terms]))


def rank_pool(
    db: Database, settings: Settings, params: RankerParams, pool: list[int]
) -> list[tuple[int, float]]:
    """BM25、向量與偏好各排一次，以倒數排名融合。回傳由高到低的（論文, 分數）。"""
    if not pool:
        return []
    terms = topic_terms(settings, params)
    vectors = paper_vectors(db, settings, pool)
    rankings = [
        (params.bm25_weight, _bm25(db, terms, set(pool))),
        (params.vector_weight, _order(topic_similarity(settings, vectors, terms))),
    ]
    preference = params.preference
    if preference and preference.embedding_model == settings.embedding.model:
        coef = np.asarray(preference.coef, dtype=np.float32)
        liking = {pid: float(vector @ coef) for pid, vector in vectors.items()}
        rankings.append((params.preference_weight, _order(liking)))
    scores = dict.fromkeys(pool, 0.0)
    for weight, order in rankings:
        for rank, pid in enumerate(order, start=1):
            scores[pid] += weight / (_RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _order(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=lambda pid: (-scores[pid], pid))


def _bm25(db: Database, terms: list[str], pool: set[int]) -> list[int]:
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms if term.strip())
    if not query:
        return []
    # 標題權重較高：標題提到主題的論文，通常比只在摘要順帶提到的更相關。
    rows = db.all(
        "SELECT rowid FROM papers_fts WHERE papers_fts MATCH ? "
        "ORDER BY bm25(papers_fts, 3.0, 1.0), rowid",
        (query,),
    )
    return [row["rowid"] for row in rows if row["rowid"] in pool]
