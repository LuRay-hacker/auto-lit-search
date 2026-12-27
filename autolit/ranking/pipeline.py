"""推薦流程。每一步都存進資料庫，中斷後從未完成的步驟續跑。"""

from __future__ import annotations

import json
from collections.abc import Iterable

import numpy as np

from autolit.core import Database, LLMProvider, Settings, get_papers
from autolit.ranking.abstract_eval import evaluate_abstracts
from autolit.ranking.embedding import paper_vectors, topic_similarity
from autolit.ranking.errors import RankingError
from autolit.ranking.params import RankerParams, active_version, load_params
from autolit.ranking.prefilter import candidate_pool, rank_pool, topic_terms
from autolit.ranking.select import Candidate, Selection, score_candidates, select

_RECENT_DAYS = 56


def run_recommend(
    db: Database, settings: Settings, llm: LLMProvider, *, depth: str, limit: int
) -> int:
    run_id, version_id = _open_run(db, settings, depth)
    params = load_params(db, version_id)
    try:
        prefilter = _prefilter(db, settings, params, run_id)
        papers = get_papers(db, prefilter)
        results = evaluate_abstracts(db, settings, llm, papers)

        failed: dict[int, str] = {}
        for paper in papers:
            result = results.get(paper.id)
            if result is None:
                failed[paper.id] = "模型未完成評估"
            elif result["relevance"] < settings.funnel.min_relevance:
                failed[paper.id] = f"主題相關度 {result['relevance']}，低於門檻"
            elif not result["grounded"]:
                failed[paper.id] = "依據不足：引句無法在原文中找到"
        passed = [p for p in papers if p.id not in failed]
        if not passed:
            raise RankingError("沒有論文通過摘要評估")

        vectors = paper_vectors(db, settings, [p.id for p in passed])
        similarity = topic_similarity(settings, vectors, topic_terms(settings, params))
        ordered = score_candidates(
            [
                Candidate(
                    paper_id=p.id,
                    relevance=results[p.id]["relevance"],
                    novelty=results[p.id]["novelty"],
                    extension=results[p.id]["extension"],
                    topic=results[p.id]["topic"],
                    authors=p.authors,
                    vector=vectors[p.id],
                    topic_similarity=similarity[p.id],
                    prefilter_score=prefilter[p.id],
                )
                for p in passed
            ],
            params.novelty_weight,
            params.extension_weight,
        )
        selection = select(ordered, settings.funnel, limit, _recent_vectors(db, settings))
        if not selection.picked:
            raise RankingError("通過評估的論文都與近 8 週的推薦過度相似")

        with db.tx():
            _record(db, run_id, "abstract", ((pid, None, reason) for pid, reason in failed.items()))
            _record(db, run_id, "abstract", ((c.paper_id, c.score, None) for c in ordered))
            _finish(db, run_id, version_id, selection, results)
            stats = {
                "prefilter": len(papers),
                "evaluated": len(results),
                "passed": len(passed),
                "recommended": len(selection.picked),
                "relaxed": selection.relaxed,
            }
            db.execute(
                "UPDATE runs SET status = 'done', error = NULL, stats = ?, "
                "finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
                (json.dumps(stats), run_id),
            )
        return run_id
    except Exception as exc:
        db.execute(
            "UPDATE runs SET status = 'failed', error = ? WHERE id = ?", (str(exc)[:500], run_id)
        )
        raise


def _open_run(db: Database, settings: Settings, depth: str) -> tuple[int, int]:
    """續跑最近一次未完成的流程；太舊的不再續跑，避免推薦過期的候選。"""
    with db.tx():
        last = db.one(
            "SELECT *, started_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) AS fresh "
            "FROM runs WHERE kind = 'recommend' AND depth = ? ORDER BY id DESC LIMIT 1",
            (f"-{settings.sources.since_days} days", depth),
        )
        if last and last["status"] != "done" and last["fresh"]:
            db.execute(
                "UPDATE runs SET status = 'running', error = NULL WHERE id = ?", (last["id"],)
            )
            return last["id"], last["ranker_version_id"]
        db.execute(
            "UPDATE runs SET status = 'failed', error = '逾期未完成，已由新的執行取代' "
            "WHERE kind = 'recommend' AND depth = ? AND status = 'running'",
            (depth,),
        )
        version_id = active_version(db)
        run_id = db.execute(
            "INSERT INTO runs (kind, depth, ranker_version_id) VALUES ('recommend', ?, ?)",
            (depth, version_id),
        ).lastrowid
    return run_id, version_id


def _prefilter(
    db: Database, settings: Settings, params: RankerParams, run_id: int
) -> dict[int, float]:
    """回傳留下的論文與分數，依名次排序。續跑時沿用同一批候選。"""
    query = (
        "SELECT paper_id, score FROM run_candidates WHERE run_id = ? AND stage = 'prefilter' "
        "AND kept = 1 ORDER BY score DESC, paper_id"
    )
    if not (rows := db.all(query, (run_id,))):
        keep = settings.funnel.prefilter
        ranked = rank_pool(db, settings, params, candidate_pool(db, settings))
        if not ranked:
            raise RankingError("沒有可推薦的候選論文，請先抓取新論文")
        with db.tx():
            _record(
                db,
                run_id,
                "prefilter",
                (
                    (pid, score, None if rank < keep else f"初篩排名未進前 {keep}")
                    for rank, (pid, score) in enumerate(ranked)
                ),
            )
        rows = db.all(query, (run_id,))
    return {row["paper_id"]: row["score"] for row in rows}


def _record(
    db: Database, run_id: int, stage: str, rows: Iterable[tuple[int, float | None, str | None]]
) -> None:
    """寫入每篇的去留。有原因代表淘汰。"""
    for paper_id, score, reason in rows:
        db.execute(
            "INSERT OR REPLACE INTO run_candidates (run_id, paper_id, stage, score, kept, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, paper_id, stage, score, int(reason is None), reason),
        )


def _recent_vectors(db: Database, settings: Settings) -> list[np.ndarray]:
    rows = db.all(
        "SELECT DISTINCT paper_id FROM recommendations "
        "WHERE created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)",
        (f"-{_RECENT_DAYS} days",),
    )
    return list(paper_vectors(db, settings, [row["paper_id"] for row in rows]).values())


def _finish(
    db: Database, run_id: int, version_id: int, selection: Selection, results: dict[int, dict]
) -> None:
    _record(db, run_id, "select", ((c.paper_id, c.score, None) for c, _ in selection.picked))
    _record(db, run_id, "select", ((pid, None, why) for pid, why in selection.rejected.items()))
    for position, (candidate, slot) in enumerate(selection.picked, start=1):
        result = results[candidate.paper_id]
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, score, reason_zh, "
            "evidence, ranker_version_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                candidate.paper_id,
                position,
                slot,
                candidate.score,
                result["reason_zh"],
                json.dumps(result["evidence"], ensure_ascii=False),
                version_id,
            ),
        )
