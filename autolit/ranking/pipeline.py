"""推薦流程。每一步都存進資料庫，中斷後從未完成的步驟續跑。"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from autolit.core import (
    Database,
    LLMError,
    LLMProvider,
    Paper,
    Preference,
    QuotaExhausted,
    RankerParams,
    RankerVersion,
    Settings,
    final_scores,
    get_paper,
    get_papers,
    interleave,
    ranker_version,
)
from autolit.core.day import day_start
from autolit.ranking import evaluations
from autolit.ranking.abstract_eval import evaluate_abstracts, prompt_version
from autolit.ranking.deep_eval import DeepItem, deep_version, evaluate_deep, review, review_version
from autolit.ranking.embedding import paper_vectors, topic_similarity
from autolit.ranking.errors import RankingError
from autolit.ranking.prefilter import (
    Ranked,
    candidate_pool,
    cut,
    new_papers,
    pick_backlog,
    rank_pool,
    topic_terms,
)
from autolit.ranking.select import Candidate, Selection, select, shortlist

_RECENT_DAYS = 56
# qwen3-embedding:0.6b 實測 2,500 篇：不同論文的相似度最高 0.917，同一篇的兩筆紀錄是 0.996。
# 只擋幾乎相同的論文。門檻太低時，近期推薦越多，誤擋的新論文也越多。
_RECENT_SIMILARITY = 0.93
_NEIGHBORS = 8
# 這兩種原因可能只是暫時的，之後的執行會重試，累計三次才不再嘗試。
_UNFINISHED = "模型未完成評估"
_UNREACHABLE = "全文來源暫時無法連線，之後再試"
_MAX_TRIES = 3
# 來源連不上時，最多改讀幾篇後面的論文。
_SPARE = 4

# 幾天內發布的論文算剛發布，涵蓋週末與審核延遲。
_JUST_OUT = 4
# 實測每篇約用掉的額度，取較高的估計。
_DEEP_COST = {"5 小時": 0.03, "每週": 0.005}
_ABSTRACT_COST = {"5 小時": 0.002, "每週": 0.0004}
_WAITING = "頂會存量分批評估，還沒輪到"
# 每天最多替幾篇「稍後讀」的論文補上中文分析，算在頂會存量的名額內。
_LATER = 5
# 每日模式至少留這麼多額度給使用者自己用。
_LEAVE = 0.2

Results = dict[int, dict[str, Any]]
_MIN_PAIRS = 5  # 至少有幾篇同時有摘要與深讀評分，才換算兩者的尺度
# （階段, 論文, 分數, 淘汰原因）
Row = tuple[str, int, float | None, str | None]


@dataclass
class _Run:
    """一次執行中各步驟共用的資料。"""

    db: Database
    settings: Settings
    id: int
    versions: dict[str, RankerVersion]
    llm: LLMProvider
    pools: dict[str, dict[int, float]] = field(default_factory=dict)
    vectors: dict[int, np.ndarray] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    daily: bool = False
    # 從判斷學到的偏好，只用來決定頂會存量先評估哪些，不影響最後排序。
    taste: Preference | None = None
    # 這次要評估的頂會存量，以及還沒評估過的總篇數。
    backlog: list[int] = field(default_factory=list)
    # 使用者標成稍後讀、還沒評估過的論文。只補分析，不參與推薦。
    later: list[int] = field(default_factory=list)
    # 每日模式今天評估幾篇新論文。
    new_limit: int = 0
    # 每日模式的新論文，不佔較早論文的名額。每週模式不區分，保持空的。
    new: list[int] = field(default_factory=list)
    # 這次沒排到全文、只依摘要推薦的論文。沒選上時，之後仍可補讀。
    skimmed: set[int] = field(default_factory=set)
    # 使用者自己提供 PDF 的論文，優先讀，但仍算在全文名額內。
    imported: set[int] = field(default_factory=set)


@dataclass
class _Ranking:
    candidates: dict[int, Candidate]
    scores: dict[str, dict[int, float]]
    orders: dict[str, list[int]]

    def merged(self, seed: int) -> list[int]:
        """決定要深讀或複查哪些論文時使用。有新版本時兩版輪流取。"""
        active, candidate = self.orders["active"], self.orders.get("candidate")
        if candidate is None:
            return active
        return [pid for pid, _ in interleave(active, candidate, len(self.candidates), seed)]

    def only(self, ids: set[int]) -> _Ranking:
        return _Ranking(
            {pid: c for pid, c in self.candidates.items() if pid in ids},
            self.scores,
            {name: [pid for pid in order if pid in ids] for name, order in self.orders.items()},
        )


def run_recommend(
    db: Database,
    settings: Settings,
    llm: LLMProvider,
    *,
    depth: str,
    limit: int,
    reviewer: LLMProvider | None = None,
    daily: bool = False,
    taste: Preference | None = None,
) -> int:
    run_id, versions = _open_run(db, settings, depth, daily)
    run = _Run(db, settings, run_id, versions, llm, daily=daily, taste=taste)
    # 續跑時沿用中斷前記下的數字，例如初篩時決定的名額。
    run.stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    if daily:
        run.settings = _daily_settings(settings, run_id)
        run.new = new_papers(db, settings, candidate_pool(db, settings))
        run.stats |= {"mode": "daily", "new_arxiv": _new_arxiv(run)}
    if "candidate" in versions:
        run.stats["candidate_version_id"] = versions["candidate"].id
    try:
        ranking, results, rows = _abstract_stage(run, llm)
        if depth == "deep":
            ranking, results, deep_rows = _deep_stage(run, llm, reviewer, ranking, results, rows)
            rows += deep_rows
        weak = _drop_weak(ranking, results, settings.daily.min_quality) if daily else {}
        selection = _select_daily(run, ranking, limit) if daily else _select(run, ranking, limit)
        selection.rejected |= weak
        run.stats |= {"recommended": len(selection.picked), "relaxed": selection.relaxed}
        with db.tx():
            _record(db, run_id, rows)
            _save(run, selection, results, ranking.scores)
            db.execute(
                "UPDATE runs SET status = 'done', error = NULL, stats = ?, "
                "finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
                (json.dumps(run.stats, ensure_ascii=False), run_id),
            )
        return run_id
    except Exception as exc:
        db.execute(
            "UPDATE runs SET status = 'failed', error = ? WHERE id = ?", (str(exc)[:500], run_id)
        )
        raise


def _daily_settings(settings: Settings, run_id: int) -> Settings:
    """把漏斗改成每日的量。較早的論文每五篇約有一篇探索，由 run_id 決定哪幾天。"""
    daily = settings.daily
    funnel = settings.funnel.model_copy(
        update={
            "prefilter": daily.evaluate,
            "abstract_keep": daily.deep,
            "abstract_explore": 0,
            "deep_keep": daily.backlog_quiet + 1,
            "explore": int(random.Random(run_id).random() < daily.backlog / 5),
        }
    )
    return settings.model_copy(update={"funnel": funnel})


def _new_arxiv(run: _Run) -> int:
    """上次每日推薦之後，才第一次收錄的 arXiv 論文數。"""
    return run.db.one(
        "SELECT count(*) FROM papers WHERE arxiv_id IS NOT NULL AND pub_status <> 'published' "
        "AND created_at > coalesce((SELECT max(started_at) FROM runs WHERE kind = 'recommend' "
        "AND status = 'done' AND id < ?), '')",
        (run.id,),
    )[0]


def _select(run: _Run, ranking: _Ranking, limit: int, **options: Any) -> Selection:
    return select(
        ranking.candidates,
        ranking.orders["active"],
        options.pop("funnel", run.settings.funnel),
        limit,
        challenger=ranking.orders.get("candidate"),
        seed=run.id,
        **options,
    )


def _select_daily(run: _Run, ranking: _Ranking, limit: int) -> Selection:
    """通過門檻的新論文全部推薦，再補幾篇較早發表的。limit 是一天的總上限。"""
    new = set(run.new)
    # 新論文有幾篇就推薦幾篇，不限制同主題或同團隊的篇數。
    everything = run.settings.funnel.model_copy(
        update={"explore": 0, "max_per_topic": limit, "max_per_team": limit}
    )
    fresh = _select(run, ranking.only(new), limit, funnel=everything)
    # 沒有新論文的日子（例如週末），多補幾篇先前收錄的。
    daily = run.settings.daily
    room = min(daily.backlog if fresh.picked else daily.backlog_quiet, limit - len(fresh.picked))
    older = _select(
        run, ranking.only(set(ranking.candidates) - new), room, recent=_recent_picks(run)
    )
    return Selection(
        fresh.picked + older.picked, fresh.rejected | older.rejected, fresh.relaxed + older.relaxed
    )


def _drop_weak(ranking: _Ranking, results: Results, minimum: int) -> dict[int, str]:
    """移除品質不足的論文，寧可少推薦。回傳淘汰原因。"""
    weak = {}
    for pid in list(ranking.candidates):
        quality = _quality(results[pid])
        if quality < minimum:
            weak[pid] = f"新穎加延伸空間 {quality:g} 分，未達每日推薦門檻 {minimum}"
            del ranking.candidates[pid]
    for name, order in ranking.orders.items():
        ranking.orders[name] = [pid for pid in order if pid not in weak]
    return weak


def _quality(result: dict[str, Any]) -> float:
    return result["novelty"] + result["extension"]


def _recent_picks(run: _Run) -> list[Candidate]:
    """近七天推薦過的已發表論文，讓每天補充的幾篇合起來仍維持多樣。"""
    rows = run.db.all(
        "SELECT DISTINCT paper_id FROM recommendations "
        "WHERE created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days')"
    )
    papers = get_papers(run.db, [row["paper_id"] for row in rows])
    papers = [p for p in papers if p.pub_status == "published"]
    known = _evaluated(run, "abstract", [p.id for p in papers])
    return [Candidate(p.id, known[p.id]["topic"], p.authors, 0) for p in papers if p.id in known]


def _evaluated(run: _Run, stage: str, paper_ids: list[int]) -> Results:
    """目前的主分析模型與提示已完成的評估。"""
    version = prompt_version if stage == "abstract" else deep_version
    return evaluations.load(run.db, stage, run.llm, version(run.settings), paper_ids)


def _abstract_stage(run: _Run, llm: LLMProvider) -> tuple[_Ranking, Results, list[Row]]:
    db, settings = run.db, run.settings
    if run.daily:
        run.later = _read_later(run)
        if run.stats.get("backlog"):
            _resize_backlog(run)
    # 新舊版本各自初篩，只評估一次聯集。
    for name, version in run.versions.items():
        run.pools[name] = _prefilter(run, version.params, name)
    papers = get_papers(db, dict.fromkeys(pid for pool in run.pools.values() for pid in pool))
    pooled = {p.id for p in papers}
    later = [p for p in get_papers(db, run.later) if p.id not in pooled]
    try:
        results = evaluate_abstracts(db, settings, llm, papers + later)
        results = {pid: result for pid, result in results.items() if pid in pooled}
    finally:
        # 中途失敗時，已完成的評估仍已存檔。立即記下篇數，之後的步驟失敗也不會顯示錯誤的進度。
        if backlog := run.stats.get("backlog"):
            backlog["evaluated"] = len(_evaluated(run, "abstract", backlog["picked"]))
        _save_stats(run)
    run.vectors = paper_vectors(db, settings, [p.id for p in papers])
    failed = _failures(settings, [p.id for p in papers], results)
    passed = [p for p in papers if p.id not in failed]
    run.stats |= {"prefilter": len(papers), "evaluated": len(results), "passed": len(passed)}
    if not passed:
        raise RankingError("沒有論文通過摘要評估，請先抓取更多論文")
    ranking = _rank(run, passed, results)
    return ranking, results, _rows("abstract", ranking, failed)


def _deep_stage(
    run: _Run,
    llm: LLMProvider,
    reviewer: LLMProvider | None,
    ranking: _Ranking,
    abstracts: Results,
    rows: list[Row],
) -> tuple[_Ranking, Results, list[Row]]:
    funnel = run.settings.funnel
    # 以前讀過、或已知沒有全文的論文直接沿用結果，不佔這次的名額。
    known = _evaluated(run, "deep", list(ranking.candidates))
    run.imported = _imported(run)
    _read_recommended(run, llm)
    # 以前沒有全文、現在有了使用者提供的 PDF，就重新排入。
    tried = _tried_before(run) - run.imported
    queue, spare = _reading_queue(run, ranking, abstracts, {*known, *tried})
    items, without, unreachable = _collect_fulltext(run, queue, spare)
    # 取全文時會補資料，可能把兩筆合併成一筆。被併掉的編號已不存在，不能再寫入紀錄；
    # 保留的那筆則可能帶來以前的推薦或標記，要再排除一次。
    alive = {p.id for p in get_papers(run.db, [pid for _, pid, _, _ in rows])}
    allowed = set(candidate_pool(run.db, run.settings))
    rows[:] = [
        (stage, pid, score, reason or (None if pid in allowed else "已推薦過或已標記"))
        for stage, pid, score, reason in rows
        if pid in alive
    ]
    items = [item for item in items if item.paper.id in allowed]
    without = [p for p in without if p.id in allowed]
    run.stats |= {"no_fulltext": len(without), "deep_read": len(items) + _read_so_far(run)}
    kept = get_papers(
        run.db,
        [pid for pid in ranking.candidates if pid in allowed and (pid in known or pid in tried)],
    )
    without += [p for p in kept if p.id not in known]
    if run.daily:
        # 超過全文名額的只依摘要推薦：新論文全部，較早發表的只補到夠用。
        # 暫時連不上來源的留到下次再讀。
        handled = {p.id for p in [*kept, *without]} | {item.paper.id for item in items}
        waiting = [
            pid
            for pid in ranking.merged(run.id)
            if pid in allowed and pid not in handled and pid not in unreachable
        ]
        older = [pid for pid in waiting if pid not in run.new]
        short = max(0, run.settings.daily.backlog - len(handled - set(run.new)))
        extra = [pid for pid in waiting if pid in run.new] + older[:short]
        without += get_papers(run.db, extra)
        run.skimmed = set(extra)
    chosen = [item.paper for item in items] + [p for p in kept if p.id in known] + without
    if not chosen:
        # 先記下連不上的論文，累計次數才算得到這次。
        with run.db.tx():
            missed = [("abstract", pid, None, _UNREACHABLE) for pid in unreachable]
            _record(run.db, run.id, missed)
        raise RankingError("候選論文都無法取得全文，稍後再執行會重試")
    reading = {p.id for p in chosen}
    for index, (stage, pid, score, reason) in enumerate(rows):
        if reason is None and pid not in reading:
            why = _UNREACHABLE if pid in unreachable else "摘要排名未進深讀名單"
            rows[index] = (stage, pid, score, why)

    # 沒有免費全文的論文（多半是付費會議）沿用摘要評估，否則永遠不會被推薦。
    # 引句的 source 是 abstract，介面可據此標示。
    results = known | evaluate_deep(run.db, run.settings, llm, items)
    # 用所有讀過全文的論文估計差距。只看還沒推薦的會低估，因為高分的都推薦掉了。
    read = [row[0] for row in run.db.all("SELECT paper_id FROM evaluations WHERE stage = 'deep'")]
    results |= _on_deep_scale(
        _evaluated(run, "abstract", read) | abstracts,
        _evaluated(run, "deep", read) | results,
        [p.id for p in without],
    )
    failed = _failures(run.settings, list(reading), results)
    passed = [p for p in chosen if p.id not in failed]
    if not passed:
        raise RankingError("沒有論文通過深讀評估")
    # 先套用以前的複查結果。否則複查後分數偏低的論文會一再佔住複查名額。
    opinions = {}
    if reviewer:
        version = review_version(run.settings)
        opinions = evaluations.load(run.db, "review", reviewer, version, [p.id for p in passed])
    ranking = _rank(run, passed, _averaged(results, opinions))

    new = set(run.new)
    order = ranking.merged(run.id)
    older = [pid for pid in order if pid not in new]
    finalists = shortlist(ranking.candidates, older, funnel, funnel.deep_keep)
    finalists += [pid for pid in order if pid in new][: run.settings.daily.recommend]
    for pid in ranking.candidates:
        if pid not in finalists:
            failed[pid] = "深讀排名未進複查名單"
    passed = [p for p in passed if p.id in finalists]
    if reviewer:
        results = _apply_review(run, reviewer, passed, results)
        for pid, reason in _failures(run.settings, finalists, results).items():
            failed[pid] = f"複查後{reason}"
        passed = [p for p in passed if p.id not in failed]
        if not passed:
            raise RankingError("沒有論文通過複查")
    ranking = _rank(run, passed, results)
    # 沒排到全文的不記成深讀，否則之後會被當成已經讀過。落選原因改記在摘要階段。
    for index, (stage, pid, score, reason) in enumerate(rows):
        if pid in run.skimmed:
            rows[index] = (stage, pid, score, reason or failed.get(pid))
    deep_rows = [row for row in _rows("deep", ranking, failed) if row[1] not in run.skimmed]
    return ranking, results, deep_rows


def _tried_before(run: _Run) -> set[int]:
    """以前的執行已進到深讀階段的論文。只是暫時失敗的不算，除非已失敗多次。"""
    rows = run.db.all(
        "SELECT paper_id FROM run_candidates WHERE run_id <> ? GROUP BY paper_id "
        "HAVING sum(stage = 'deep' AND coalesce(reason, '') <> ?) > 0 "
        "OR sum((stage = 'deep' AND reason = ?) OR reason = ?) >= ?",
        (run.id, _UNFINISHED, _UNFINISHED, _UNREACHABLE, _MAX_TRIES),
    )
    return {row["paper_id"] for row in rows}


def _read_so_far(run: _Run) -> int:
    """這次執行已讀完幾篇，包含中斷前讀的，要從名額扣除。"""
    rows = run.db.all(
        "SELECT paper_id, paper_id IN (SELECT paper_id FROM run_candidates "
        "WHERE stage = 'deep' AND run_id <> ? AND coalesce(reason, '') <> ?) AS before "
        "FROM evaluations WHERE stage = 'deep' AND provider = ? AND model = ? "
        "AND created_at >= (SELECT started_at FROM runs WHERE id = ?)",
        (run.id, _UNFINISHED, run.llm.name, run.llm.model, run.id),
    )
    return sum(not row["before"] or row["paper_id"] in run.imported for row in rows)


def _imported(run: _Run) -> set[int]:
    from autolit import sources

    return sources.imported(run.db, run.settings)


def _read_recommended(run: _Run, llm: LLMProvider) -> None:
    """已推薦過、當時只看摘要的論文，有了使用者提供的 PDF 就補讀，結果顯示在原本的推薦上。"""
    rows = run.db.all(
        "SELECT paper_id, max(id) AS latest FROM recommendations WHERE paper_id NOT IN "
        "(SELECT paper_id FROM evaluations WHERE stage = 'deep') GROUP BY paper_id "
        "ORDER BY latest DESC"
    )
    waiting = [row["paper_id"] for row in rows if row["paper_id"] in run.imported]
    if not waiting:
        return
    items, _, _ = _collect_fulltext(run, waiting[: max(0, _room(run))], [])
    try:
        done = evaluate_deep(run.db, run.settings, llm, items)
    except QuotaExhausted:
        raise
    except LLMError as exc:
        # 補讀失敗不影響當天的推薦，下次再試。
        run.stats["imported_error"] = str(exc)[:200]
        return
    run.stats["imported_read"] = len(done)


def _room(run: _Run) -> int:
    """這次還能新讀幾篇全文。"""
    count = run.settings.funnel.abstract_keep - _read_so_far(run)
    return min(count, _affordable(run)) if run.daily else count


def _affordable(run: _Run) -> int:
    """依剩餘額度還能讀幾篇全文。"""
    return _within_quota(run, run.settings.funnel.abstract_keep, _DEEP_COST)


def _within_quota(
    run: _Run, wanted: int, cost: dict[str, float], reserved: dict[str, float] | None = None
) -> int:
    """剩餘額度夠做幾篇，至少留一部分給使用者。reserved 是同一天其他工作還要用的額度。

    查不到額度時不縮減，由模型層決定要不要停止。
    """
    try:
        windows = run.llm.quota() if hasattr(run.llm, "quota") else []
    except LLMError:
        windows = []
    for window in windows:
        name = next((name for name in cost if name in window.name), None)
        if name is None:
            continue
        spare = window.remaining - _LEAVE
        if "每週" in window.name and window.resets_at:
            # 平均分給重置前的每一天，避免前幾天就用完。
            spare /= max(1, (window.resets_at - datetime.now(UTC)).total_seconds() / 86400)
        spare -= (reserved or {}).get(name, 0)
        wanted = min(wanted, max(0, int(spare / cost[name] + 1e-9)))
    return wanted


def _reading_queue(
    run: _Run, ranking: _Ranking, abstracts: Results, skip: set[int]
) -> tuple[list[int], list[int]]:
    """這次要新讀的論文，以及連不上來源時的替補。多數依排名，並保留名額給離主題較遠者。"""
    funnel, candidates = run.settings.funnel, ranking.candidates
    order = [pid for pid in ranking.merged(run.id) if pid not in skip]
    count = _room(run)
    if run.daily:
        run.stats["deep_limit"] = max(0, count)
    if count <= 0 or not order:
        return [], []
    mine = [pid for pid in order if pid in run.imported][:count]
    if mine:
        order = [pid for pid in order if pid not in mine]
        count -= len(mine)
        if not count or not order:
            return mine, order[:_SPARE]
    if run.daily:
        # 先讀今天才評估的新論文，再補讀之前沒排到的，並留一個名額給較早發表的。
        # 摘要就未達門檻的新論文不必讀全文。
        minimum = run.settings.daily.min_quality
        new = [pid for pid in order if pid in run.new and _quality(abstracts[pid]) >= minimum]
        rows = run.db.all(
            "SELECT DISTINCT paper_id FROM run_candidates WHERE stage = 'abstract' AND run_id <> ?",
            (run.id,),
        )
        seen = {row["paper_id"] for row in rows}
        new.sort(key=lambda pid: pid in seen)
        older = [pid for pid in order if pid not in run.new]
        first = max(1, count - 1)
        queue = new[:first] + older[: count - len(new[:first])]
        queue += [pid for pid in new[first:] + older if pid not in queue]
        return mine + queue[:count], queue[count : count + _SPARE]
    explore = min(funnel.abstract_explore, count - 1)
    main = shortlist(candidates, order, funnel, count - explore, scale=2)
    middle = np.median([c.topic_similarity for c in candidates.values()])
    rest = [pid for pid in order if pid not in main]
    far = [pid for pid in rest if candidates[pid].topic_similarity <= middle][:explore]
    # 離主題較遠者不足時，依排名補滿。
    queue = main + far + [pid for pid in rest if pid not in far]
    return mine + queue[:count], queue[count : count + _SPARE]


def _collect_fulltext(
    run: _Run, queue: list[int], spare: list[int]
) -> tuple[list[DeepItem], list[Paper], set[int]]:
    """依序取得全文，回傳可深讀的、沒有全文的，以及暫時連不上來源的論文。

    來源有連線間隔限制，不平行處理。
    """
    from autolit import sources

    items: list[DeepItem] = []
    without: list[Paper] = []
    unreachable: set[int] = set()
    if not queue:
        return items, without, unreachable
    corpus = _Corpus(run)
    for pid in [*queue, *spare]:
        if len(items) + len(without) == len(queue):
            break
        if get_paper(run.db, pid) is None:  # 前面的論文補資料時，把這筆併掉了。
            continue
        try:
            text = sources.get_fulltext(run.db, run.settings, pid)
        except sources.SourceError:
            unreachable.add(pid)
            continue
        paper = get_paper(run.db, pid)
        if paper is None:
            continue
        if text:
            items.append(DeepItem(paper, text, corpus.neighbors(paper)))
        else:
            without.append(paper)
    # 先收集的論文也可能在後面被併掉。
    alive = {p.id for p in get_papers(run.db, [*queue, *spare])}
    items = [item for item in items if item.paper.id in alive]
    return items, [p for p in without if p.id in alive], unreachable & alive


class _Corpus:
    """資料庫中已有向量的論文，用來找相近的既有研究。"""

    def __init__(self, run: _Run) -> None:
        self._db = run.db
        model = run.settings.embedding.model
        rows = run.db.all("SELECT paper_id, vector FROM embeddings WHERE model = ?", (model,))
        self._ids = [row["paper_id"] for row in rows]
        self._matrix = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])

    def neighbors(self, paper: Paper) -> list[Paper]:
        """最相近且沒有比本文更晚發表的論文。"""
        vector = self._matrix[self._ids.index(paper.id)]
        found = []
        for index in np.argsort(-(self._matrix @ vector)):
            other = get_paper(self._db, self._ids[index])
            if other is None or other.id == paper.id or _later(other, paper):
                continue
            found.append(other)
            if len(found) == _NEIGHBORS:
                break
        return found


def _later(other: Paper, paper: Paper) -> bool:
    if other.published_at and paper.published_at:
        return other.published_at > paper.published_at
    return bool(other.year and paper.year and other.year > paper.year)


def _apply_review(
    run: _Run, reviewer: LLMProvider, papers: list[Paper], results: Results
) -> Results:
    """兩個模型的分數取平均。複查只是第二意見，失敗時照常推薦並留下紀錄。"""
    try:
        opinions = review(run.db, run.settings, reviewer, papers, results)
    except LLMError as exc:
        # 複查給分較嚴。只有部分論文複查時若照樣平均，等於處罰有複查的論文，所以整批不採用。
        # 已完成的部分有存檔，下次不必重做。
        run.stats |= {"reviewed": 0, "review_error": str(exc)[:200], "review_code": exc.code}
        return results
    if len(opinions) < len(papers):
        run.stats |= {
            "reviewed": 0,
            "review_error": f"複查只回傳 {len(opinions)}/{len(papers)} 篇，這次不採用",
            "review_code": "model",
        }
        return results
    run.stats["reviewed"] = len(opinions)
    return _averaged(results, opinions)


def _on_deep_scale(abstracts: Results, deep: Results, paper_ids: list[int]) -> Results:
    """把摘要評估換算成深讀的尺度。

    讀過全文後給分通常較低，不換算的話，沒有全文的論文反而會排在讀過全文的前面。
    """
    pairs = [(deep[pid], abstracts[pid]) for pid in deep if pid in abstracts]
    if len(pairs) < _MIN_PAIRS:
        return {pid: abstracts[pid] for pid in paper_ids}
    drop = {
        key: sum(after[key] - before[key] for after, before in pairs) / len(pairs)
        for key in ("novelty", "extension")
    }
    return {
        pid: abstracts[pid]
        | {key: min(10.0, max(0.0, abstracts[pid][key] + drop[key])) for key in drop}
        for pid in paper_ids
    }


def _averaged(results: Results, opinions: Results) -> Results:
    merged = dict(results)
    for pid, opinion in opinions.items():
        average = {
            k: (results[pid][k] + opinion[k]) / 2 for k in ("relevance", "novelty", "extension")
        }
        merged[pid] = results[pid] | average
    return merged


def _rank(run: _Run, papers: list[Paper], results: Results) -> _Ranking:
    settings = run.settings
    vectors = {p.id: run.vectors[p.id] for p in papers}
    similarity, _ = topic_similarity(
        settings, vectors, topic_terms(settings, run.versions["active"].params)
    )
    candidates = {
        p.id: Candidate(p.id, results[p.id]["topic"], p.authors, similarity[p.id]) for p in papers
    }
    ranking = _Ranking(candidates, {}, {})
    for name, version in run.versions.items():
        own = {pid: results[pid] for pid in run.pools[name] if pid in candidates}
        ranking.scores[name] = _score(settings, version.params, own, vectors)
        ranking.orders[name] = _order(ranking.scores[name], own, run.pools[name])
    return ranking


def _open_run(
    db: Database, settings: Settings, depth: str, daily: bool
) -> tuple[int, dict[str, RankerVersion]]:
    """續跑同一種 depth 最近一次未完成的流程；太舊的不再續跑，避免推薦過期的候選。"""
    # 每日模式隔天就重新開始，才會納入新論文。
    week = datetime.now(UTC) - timedelta(days=settings.sources.since_days)
    oldest = f"{day_start() if daily else week:%Y-%m-%dT%H:%M:%SZ}"
    mode = "daily" if daily else "weekly"
    with db.tx():
        last = db.one(
            "SELECT *, started_at >= ? AS fresh "
            "FROM runs WHERE kind = 'recommend' AND depth = ? "
            "AND coalesce(json_extract(stats, '$.mode'), 'weekly') = ? ORDER BY id DESC LIMIT 1",
            (oldest, depth, mode),
        )
        if last and last["status"] != "done" and last["fresh"]:
            db.execute(
                "UPDATE runs SET status = 'running', error = NULL WHERE id = ?", (last["id"],)
            )
            # 續跑時沿用開始時的版本，即使期間換過版本。
            versions = {"active": _version(db, last["ranker_version_id"])}
            if candidate_id := json.loads(last["stats"]).get("candidate_version_id"):
                versions["candidate"] = _version(db, candidate_id)
            return last["id"], versions
        db.execute(
            "UPDATE runs SET status = 'failed', error = '逾期未完成，已由新的執行取代' "
            "WHERE kind = 'recommend' AND depth = ? AND status = 'running' "
            "AND coalesce(json_extract(stats, '$.mode'), 'weekly') = ?",
            (depth, mode),
        )
        versions = {"active": ranker_version(db, "active")}
        stats: dict[str, Any] = {"mode": "daily"} if daily else {}
        if candidate := ranker_version(db, "candidate"):
            versions["candidate"] = candidate
            stats["candidate_version_id"] = candidate.id
        run_id = db.execute(
            "INSERT INTO runs (kind, depth, ranker_version_id, stats) "
            "VALUES ('recommend', ?, ?, ?)",
            (depth, versions["active"].id, json.dumps(stats)),
        ).lastrowid
    return run_id, versions


def _version(db: Database, version_id: int) -> RankerVersion:
    row = db.one("SELECT id, params FROM ranker_versions WHERE id = ?", (version_id,))
    return RankerVersion(id=row["id"], params=RankerParams(**json.loads(row["params"])))


def _save_stats(run: _Run) -> None:
    run.db.execute(
        "UPDATE runs SET stats = ? WHERE id = ?",
        (json.dumps(run.stats, ensure_ascii=False), run.id),
    )


def _prefilter(run: _Run, params: RankerParams, name: str) -> dict[int, float]:
    """回傳留下的論文與分數，依名次排序。續跑時沿用同一批候選。

    評估過的論文全部保留；名額只用在還沒評估的論文，否則舊論文會佔滿名額。
    """
    db, settings = run.db, run.settings
    stage = "prefilter" if name == "active" else f"prefilter_{name}"
    query = (
        "SELECT paper_id, score FROM run_candidates WHERE run_id = ? AND stage = ? "
        "AND kept = 1 ORDER BY score DESC, paper_id"
    )
    if not (rows := db.all(query, (run.id, stage))):
        ranked = rank_pool(db, settings, params, candidate_pool(db, settings))
        if not ranked:
            raise RankingError("沒有可推薦的候選論文，請先抓取新論文")
        known = _evaluated(run, "abstract", [r.paper_id for r in ranked])
        # 新舊版本共用同一個名額上限。
        quota = max(1, settings.funnel.prefilter // len(run.versions))
        # 先排除太相似的，不為它們消耗額度，也不佔名額。
        similar = _too_similar(db, settings, [r.paper_id for r in ranked])
        todo = [r for r in ranked if r.paper_id not in known and r.paper_id not in similar]
        dropped = similar | (_daily_cut(run, todo) if run.daily else cut(todo, quota))
        with db.tx():
            _record(
                db, run.id, [(stage, r.paper_id, r.score, dropped.get(r.paper_id)) for r in ranked]
            )
            _save_stats(run)
        rows = db.all(query, (run.id, stage))
    return {row["paper_id"]: row["score"] for row in rows}


def _new_limit(run: _Run, waiting: int) -> int:
    """今天評估幾篇新論文。積壓時挪用頂會存量的名額，每天的總篇數不變。"""
    daily, usual = run.settings.daily, run.settings.funnel.prefilter
    extra = min(waiting - usual, daily.backlog_evaluate - daily.backlog_minimum)
    if extra <= 0:
        return usual
    return usual + _within_quota(run, extra, _ABSTRACT_COST, _reserved(run, usual))


def _read_later(run: _Run) -> list[int]:
    """使用者標成稍後讀、還沒有摘要評估的論文。額度不足時略過。"""
    rows = run.db.all(
        "SELECT p.id FROM latest_feedback f JOIN papers p ON p.id = f.paper_id "
        "WHERE f.reading_state = 'later' AND coalesce(p.abstract, '') <> '' ORDER BY f.id"
    )
    ids = [row["id"] for row in rows]
    known = _evaluated(run, "abstract", ids)
    waiting = [pid for pid in ids if pid not in known][:_LATER]
    if not waiting:
        return []
    reserved = _reserved(run, run.settings.funnel.prefilter)
    return waiting[: _within_quota(run, len(waiting), _ABSTRACT_COST, reserved)]


def _reserved(run: _Run, new_count: int) -> dict[str, float]:
    """新論文的摘要與當天的全文要用的額度。"""
    deep = run.settings.funnel.abstract_keep
    return {
        name: new_count * _ABSTRACT_COST[name] + deep * _DEEP_COST[name] for name in _ABSTRACT_COST
    }


def _daily_cut(run: _Run, todo: list[Ranked]) -> dict[int, str]:
    """新論文優先評估，超過一天的上限才留到隔天。頂會存量另有名額。"""
    if "active" not in run.pools:
        # 近幾天發布的由新到舊；更早、還在等待的依初篩分數，過期前先看最相關的。
        rank = {r.paper_id: index for index, r in enumerate(todo)}
        since = datetime.now(UTC).date() - timedelta(days=_JUST_OUT)
        dates = {p.id: p.published_at or date.min for p in get_papers(run.db, run.new)}
        latest = [pid for pid in run.new if dates[pid] >= since]
        waiting = [pid for pid in run.new if dates[pid] < since]
        run.new = latest + sorted(waiting, key=lambda pid: rank.get(pid, len(rank)))
    unread = {r.paper_id for r in todo}
    new = [pid for pid in run.new if pid in unread]
    if "active" not in run.pools:
        run.new_limit = _new_limit(run, len(new))
    limit = run.new_limit
    run.stats["new_waiting"] = len(new[limit:])
    older = [r for r in todo if r.paper_id not in run.new]
    if "active" not in run.pools:
        # 新舊版本評估同一批存量，差別只在最後排序。
        borrowed = limit - run.settings.funnel.prefilter
        wanted = max(0, run.settings.daily.backlog_evaluate - borrowed - len(run.later))
        run.backlog = _todays_backlog(run, older, min(limit, len(new)), wanted)
    keep = set(run.backlog)
    dropped = {r.paper_id: _WAITING for r in older if r.paper_id not in keep}
    return dropped | {pid: f"今天已評估 {limit} 篇新論文，留到隔天" for pid in new[limit:]}


def _resize_backlog(run: _Run) -> None:
    """續跑時依目前的額度重新決定存量名額。已評估的保留，只調整還沒評估的。"""
    db, picked = run.db, run.stats["backlog"]["picked"]
    wanted = run.stats["backlog"].get("wanted", run.settings.daily.backlog_evaluate)
    known = _evaluated(run, "abstract", picked)
    done = [pid for pid in picked if pid in known]
    waiting = db.all(
        "SELECT DISTINCT paper_id FROM run_candidates WHERE run_id = ? AND reason = ? "
        "AND stage IN ('prefilter', 'prefilter_candidate')",
        (run.id, _WAITING),
    )
    ids = {row["paper_id"] for row in waiting} | set(picked)
    # 這段期間在其他流程評估過的不必再選。
    undone = ids - set(_evaluated(run, "abstract", sorted(ids)))
    # 只選目前仍可推薦的，例如排除中斷期間使用者已看過的論文。
    older = sorted(undone & set(candidate_pool(db, run.settings)))
    ranked = rank_pool(db, run.settings, run.versions["active"].params, older) if older else []
    kept = db.all(
        "SELECT paper_id FROM run_candidates WHERE run_id = ? AND stage = 'prefilter' AND kept = 1",
        (run.id,),
    )
    new = {row["paper_id"] for row in kept} & set(run.new)
    left = len(new) - len(_evaluated(run, "abstract", sorted(new)))
    chosen = set(_todays_backlog(run, ranked, left, wanted, done))
    with db.tx():
        for pid in undone:
            reason = None if pid in chosen else _WAITING
            db.execute(
                "UPDATE run_candidates SET kept = ?, reason = ? WHERE run_id = ? AND paper_id = ? "
                "AND stage IN ('prefilter', 'prefilter_candidate')",
                (int(reason is None), reason, run.id, pid),
            )
        _save_stats(run)


def _todays_backlog(
    run: _Run, older: list[Ranked], new_count: int, wanted: int, done: Sequence[int] = ()
) -> list[int]:
    """頂會存量有自己的名額，只在新論文大量積壓或額度不足時縮減。

    wanted 是額度充足時的名額。done 是這次執行中斷前已評估的存量，算在名額內，不會重做。
    """
    settings = run.settings
    left = max(0, wanted - len(done))
    # 新論文與全文優先，剩下的額度才給存量。
    limit = _within_quota(run, left, _ABSTRACT_COST, _reserved(run, new_count))
    picked: list[int] = []
    if limit and older:
        active = run.versions["active"].params
        liked = active.model_copy(update={"preference": run.taste}) if run.taste else active
        papers = get_papers(run.db, [r.paper_id for r in older])
        year = {p.id: p.year or (p.published_at.year if p.published_at else 0) for p in papers}
        # 新的年份先評估，全部評估完才輪到前一年。
        for latest in sorted(set(year.values()), reverse=True):
            plain = [r for r in older if year[r.paper_id] == latest]
            ranked = rank_pool(run.db, settings, liked, [r.paper_id for r in plain])
            room = limit - len(picked)
            picked += pick_backlog(ranked, plain, room, settings.topics.core_terms)
            if len(picked) >= limit:
                break
    picked = [*done, *picked]
    run.stats["backlog"] = {
        "total": len(older) + len(done),
        "picked": picked,
        "evaluated": len(done),
        "wanted": wanted,
        "limit": limit + len(done),
        "code": "quota" if limit < left else None,
    }
    return picked


def _failures(settings: Settings, paper_ids: list[int], results: Results) -> dict[int, str]:
    failed = {}
    for pid in paper_ids:
        result = results.get(pid)
        if result is None:
            failed[pid] = _UNFINISHED
        elif result["relevance"] < settings.funnel.min_relevance:
            failed[pid] = f"主題相關度 {result['relevance']:g}，低於門檻"
        elif not result["grounded"]:
            failed[pid] = "依據不足：引句無法在原文中找到"
    return failed


def _score(
    settings: Settings,
    params: RankerParams,
    results: Results,
    vectors: dict[int, np.ndarray],
) -> dict[int, float]:
    liking = None
    if params.preference and params.preference.embedding_model == settings.embedding.model:
        liking = params.preference.scores({pid: vectors[pid] for pid in results})
    return final_scores(results, params, liking)


def _order(scores: dict[int, float], results: Results, prefilter: dict[int, float]) -> list[int]:
    """同分時先看相關度，再看初篩分數。"""
    return sorted(
        scores, key=lambda pid: (-scores[pid], -results[pid]["relevance"], -prefilter[pid], pid)
    )


def _rows(stage: str, ranking: _Ranking, failed: dict[int, str]) -> list[Row]:
    scores = {**ranking.scores.get("candidate", {}), **ranking.scores["active"]}
    kept: list[Row] = [(stage, pid, scores.get(pid), None) for pid in ranking.candidates]
    return kept + [(stage, pid, None, reason) for pid, reason in failed.items()]


def _record(db: Database, run_id: int, rows: list[Row]) -> None:
    """寫入每篇的去留。有原因代表淘汰。"""
    for stage, paper_id, score, reason in rows:
        db.execute(
            "INSERT OR REPLACE INTO run_candidates (run_id, paper_id, stage, score, kept, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, paper_id, stage, score, int(reason is None), reason),
        )


def _too_similar(db: Database, settings: Settings, paper_ids: list[int]) -> dict[int, str]:
    """與近期推薦幾乎相同的論文，回傳淘汰原因。"""
    recent = _recent_vectors(db, settings)
    if not recent:
        return {}
    vectors = paper_vectors(db, settings, paper_ids)
    closest = (np.stack(list(vectors.values())) @ np.stack(recent).T).max(axis=1)
    return {
        pid: "與近 8 週推薦過度相似"
        for pid, value in zip(vectors, closest, strict=True)
        if value > _RECENT_SIMILARITY
    }


def _recent_vectors(db: Database, settings: Settings) -> list[np.ndarray]:
    rows = db.all(
        "SELECT DISTINCT paper_id FROM recommendations "
        "WHERE created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)",
        (f"-{_RECENT_DAYS} days",),
    )
    return list(paper_vectors(db, settings, [row["paper_id"] for row in rows]).values())


def _save(
    run: _Run, selection: Selection, results: Results, scores: dict[str, dict[int, float]]
) -> None:
    rejected = selection.rejected.items()
    _record(run.db, run.id, [("select", pid, None, why) for pid, why in rejected])
    for position, pick in enumerate(selection.picked, start=1):
        pid, result = pick.paper_id, results[pick.paper_id]
        version = run.versions.get(pick.source or "")
        score = scores["candidate" if pick.source == "candidate" else "active"][pid]
        _record(run.db, run.id, [("select", pid, score, None)])
        run.db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, score, reason_zh, "
            "evidence, ranker_version_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run.id,
                pid,
                position,
                pick.slot,
                score,
                result["reason_zh"],
                json.dumps(result["evidence"], ensure_ascii=False),
                version.id if version else None,
            ),
        )
