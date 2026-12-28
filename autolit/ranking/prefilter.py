"""候選池與本地初篩。不呼叫訂閱模型。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from autolit.core import Database, RankerParams, Settings, withdrawn_papers
from autolit.ranking.embedding import paper_vectors, topic_similarity

_RRF_K = 60
# 單一子題最多占初篩名額的比例，避免用詞特別固定的子題占滿名額。
_MAX_SHARE = 6
# 頂會存量每天的名額中，單一主題的上限，以及保留給其他主題的比例。
_BACKLOG_SHARE = 0.25
_BACKLOG_EXPLORE = 0.2
# 晚到的預印本，發布日最多比收錄日早幾天。
_LATE_DAYS = 30
# 還沒評估的預印本會一直等到輪到為止，額度不足或電腦幾天沒開也不會漏看。
# 評估後再保留 since_days 天，當天才能推薦，沒讀到全文的也有機會補讀。
# 只設寬鬆的上限，避免一直評估失敗的論文永遠佔著名額。
_WAIT = timedelta(days=60)


@dataclass
class Ranked:
    paper_id: int
    score: float
    subtopic: str


def candidate_pool(
    db: Database, settings: Settings, *, include_recommended: bool = False
) -> list[int]:
    """近期新論文，加上尚未推薦、使用者也沒有標記過的已發表論文。

    專家代評值得讀的仍可推薦給使用者。已撤回的論文不列入。
    """
    last = db.one(
        "SELECT max(started_at) AS at FROM runs WHERE kind = 'recommend' AND status = 'done'"
    )["at"]
    today = datetime.now(UTC).date()
    # 上次執行後才公布的論文也要納入，漏跑幾週時不會遺失。
    base = min(today, date.fromisoformat(last[:10])) if last else today
    cutoff = (base - timedelta(days=settings.sources.since_days)).isoformat()
    # 來源中斷後補抓回來的預印本，發布日較早，但仍是第一次看到。
    waiting = (base - _WAIT).isoformat()
    rows = db.all(
        """
        SELECT id FROM papers p
        WHERE coalesce(abstract, '') <> ''
          AND (
              pub_status = 'published'
              OR substr(coalesce(published_at, created_at), 1, 10) >= :cutoff
              OR (published_at >= date(created_at, :late) AND (
                  created_at >= :cutoff
                  OR created_at >= :waiting AND NOT EXISTS (
                      SELECT 1 FROM evaluations e
                      WHERE e.paper_id = p.id AND e.stage = 'abstract'
                        AND e.created_at < :cutoff
                  )
              ))
          )
          AND NOT EXISTS (
              SELECT 1 FROM latest_feedback f WHERE f.paper_id = p.id AND (
                  f.worth_reading = 0 OR f.reading_state IS NOT NULL
                  OR (f.rater = 'user' AND f.worth_reading IS NOT NULL)
              )
          )
          AND (:all OR NOT EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id))
        ORDER BY id
        """,
        {
            "cutoff": cutoff,
            "waiting": waiting,
            "late": f"-{_LATE_DAYS} days",
            "all": int(include_recommended),
        },
    )
    withdrawn = withdrawn_papers(db)
    return [row["id"] for row in rows if row["id"] not in withdrawn]


def new_papers(db: Database, settings: Settings, pool: list[int]) -> list[int]:
    """候選池中的新論文，由新到舊：所有預印本，以及最近才發表的正式論文。"""
    cutoff = (datetime.now(UTC).date() - timedelta(days=settings.sources.since_days)).isoformat()
    rows = db.all(
        "SELECT id FROM papers WHERE pub_status <> 'published' OR published_at >= ? "
        "ORDER BY coalesce(published_at, created_at) DESC, id DESC",
        (cutoff,),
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


def pick_backlog(
    ranked: list[Ranked], plain: list[Ranked], keep: int, core_terms: list[str]
) -> list[int]:
    """從頂會存量選出今天要評估的論文。

    多數依含偏好的排名；其餘依不含偏好的排名，優先給今天還沒選到的主題，避免越推越窄。
    還有其他主題可選時，單一主題不超過上限。
    """

    def topic(item: Ranked) -> str:
        # 核心詞只是同一主題的不同寫法。
        return "core" if item.subtopic in core_terms else item.subtopic

    most = max(1, int(keep * _BACKLOG_SHARE))
    counts: Counter[str] = Counter()
    chosen: dict[int, None] = {}

    def take(item: Ranked) -> None:
        chosen[item.paper_id] = None
        counts[topic(item)] += 1

    for item in ranked:
        if len(chosen) >= keep - int(keep * _BACKLOG_EXPLORE):
            break
        if counts[topic(item)] < most:
            take(item)
    queues: dict[str, list[Ranked]] = {}
    for item in plain:
        if item.paper_id not in chosen:
            queues.setdefault(topic(item), []).append(item)
    while len(chosen) < keep and queues:
        open_topics = [t for t in queues if counts[t] < most] or list(queues)
        name = min(open_topics, key=lambda t: counts[t])
        take(queues[name].pop(0))
        if not queues[name]:
            del queues[name]
    return list(chosen)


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
