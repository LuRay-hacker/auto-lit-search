"""候選池與本地初篩。不呼叫訂閱模型。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from autolit.core import Database, RankerParams, Settings, excluded_papers
from autolit.ranking.embedding import paper_vectors, topic_similarity

_RRF_K = 60
# 單一子題最多占初篩名額的比例，避免用詞特別固定的子題占滿名額。
_MAX_SHARE = 6
# 還沒評估的新論文會一直等到輪到為止，額度不足或電腦幾天沒開也不會漏看。
# 評估後再保留 since_days 天，當天才能推薦，沒讀到全文的也有機會補讀。
# 只設寬鬆的上限，避免一直評估失敗的論文永遠佔著名額。
WAIT = timedelta(days=60)

# 還能進每日推薦的新論文。cutoff 與 waiting 由 _dates 產生。
_CURRENT = """
    backlog = 0 AND (
        substr(coalesce(published_at, created_at), 1, 10) >= :cutoff
        OR created_at >= :cutoff
        OR created_at >= :waiting AND NOT EXISTS (
            SELECT 1 FROM evaluations e
            WHERE e.paper_id = p.id AND e.stage = 'abstract' AND e.created_at < :cutoff
        )
    )
"""


@dataclass
class Ranked:
    paper_id: int
    score: float
    subtopic: str


def candidate_pool(
    db: Database, settings: Settings, *, include_recommended: bool = False
) -> list[int]:
    """近期新論文與舊論文庫中，尚未推薦、使用者也沒有標記過的論文。

    專家代評值得讀的仍可推薦給使用者。已撤回或來源是掠奪性的論文不列入。
    """
    rows = db.all(
        f"""
        SELECT id FROM papers p
        WHERE coalesce(abstract, '') <> ''
          AND (pub_status = 'published' OR backlog = 1 OR {_CURRENT})
          AND NOT EXISTS (
              SELECT 1 FROM latest_feedback f WHERE f.paper_id = p.id AND (
                  f.worth_reading = 0 OR f.reading_state IS NOT NULL
                  OR (f.rater = 'user' AND f.worth_reading IS NOT NULL)
              )
          )
          AND (:all OR NOT EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id))
        ORDER BY id
        """,
        {**_dates(db, settings), "all": int(include_recommended)},
    )
    excluded = excluded_papers(db)
    return [row["id"] for row in rows if row["id"] not in excluded]


def _dates(db: Database, settings: Settings) -> dict[str, str]:
    last = db.one(
        "SELECT max(started_at) AS at FROM runs WHERE kind = 'recommend' AND status = 'done'"
    )["at"]
    today = datetime.now(UTC).date()
    # 上次執行後才公布的論文也要納入，漏跑幾週時不會遺失。
    base = min(today, date.fromisoformat(last[:10])) if last else today
    return {
        "cutoff": (base - timedelta(days=settings.sources.since_days)).isoformat(),
        "waiting": (base - WAIT).isoformat(),
    }


def new_papers(db: Database, settings: Settings, pool: list[int]) -> list[int]:
    """候選池中的每日新論文，由新到舊。舊論文庫的不列入。"""
    rows = db.all(
        f"SELECT id FROM papers p WHERE {_CURRENT} "
        "ORDER BY coalesce(published_at, created_at) DESC, id DESC",
        _dates(db, settings),
    )
    allowed = set(pool)
    return [row["id"] for row in rows if row["id"] in allowed]


def topic_terms(settings: Settings, params: RankerParams) -> list[str]:
    topics = settings.topics
    return list(dict.fromkeys([*topics.core_terms, *topics.adjacent_terms, *params.extra_terms]))


def rank_pool(
    db: Database, settings: Settings, params: RankerParams, pool: list[int]
) -> list[Ranked]:
    """BM25、向量與偏好各排一次，以倒數排名融合，由高到低回傳。"""
    if not pool:
        return []
    terms = topic_terms(settings, params)
    vectors = paper_vectors(db, settings, pool)
    similarity, subtopics = topic_similarity(settings, vectors, terms)
    rankings = [
        (params.bm25_weight, _bm25(db, terms, set(pool))),
        (params.vector_weight, similarity),
    ]
    preference = params.preference
    if preference and preference.embedding_model == settings.embedding.model:
        rankings.append((params.preference_weight, preference.scores(vectors)))
    fused = dict.fromkeys(vectors, 0.0)
    for weight, scores in rankings:
        order = sorted(scores, key=lambda pid: (-scores[pid], pid))
        for rank, pid in enumerate(order, start=1):
            fused[pid] += weight / (_RRF_K + rank)
    ranked = [Ranked(pid, score, subtopics[pid]) for pid, score in fused.items()]
    return sorted(ranked, key=lambda r: (-r.score, r.paper_id))


def cut(ranked: list[Ranked], keep: int) -> dict[int, str]:
    """決定初篩淘汰哪些論文，回傳淘汰原因。名額有剩時不限制子題。"""
    per_subtopic = max(1, keep // _MAX_SHARE)
    counts: Counter[str] = Counter()
    kept: list[int] = []
    skipped: list[int] = []
    for item in ranked:
        if len(kept) == keep:
            break
        if counts[item.subtopic] < per_subtopic:
            counts[item.subtopic] += 1
            kept.append(item.paper_id)
        else:
            skipped.append(item.paper_id)
    refill = keep - len(kept)
    kept_ids = {*kept, *skipped[:refill]}
    crowded = set(skipped[refill:])
    return {
        r.paper_id: "同子題已有足夠候選" if r.paper_id in crowded else f"初篩排名未進前 {keep}"
        for r in ranked
        if r.paper_id not in kept_ids
    }


def baseline_scores(
    db: Database, settings: Settings, paper_ids: list[int]
) -> dict[str, dict[int, float]]:
    """回測用的基準分數。沒有命中任何主題詞的論文，BM25 為 0。"""
    terms = topic_terms(settings, RankerParams())
    matched = _bm25(db, terms, set(paper_ids))
    vectors = paper_vectors(db, settings, paper_ids)
    return {
        "bm25": {pid: matched.get(pid, 0.0) for pid in vectors},
        "vector": topic_similarity(settings, vectors, terms)[0],
    }


def _bm25(db: Database, terms: list[str], pool: set[int]) -> dict[int, float]:
    """只回傳有命中的論文，分數越高越相關。"""
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms if term.strip())
    # 標題權重較高：標題提到主題的論文，通常比只在摘要順帶提到的更相關。
    rows = db.all(
        "SELECT rowid, bm25(papers_fts, 3.0, 1.0) AS cost FROM papers_fts WHERE papers_fts MATCH ?",
        (query,),
    )
    return {row["rowid"]: -row["cost"] for row in rows if row["rowid"] in pool}
