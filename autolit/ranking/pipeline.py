"""推薦流程。每一步都存進資料庫，中斷後從未完成的步驟續跑。"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import numpy as np

from autolit.core import (
    Database,
    LLMProvider,
    RankerParams,
    RankerVersion,
    Settings,
    final_scores,
    get_papers,
    ranker_version,
)
from autolit.ranking.abstract_eval import evaluate_abstracts
from autolit.ranking.embedding import paper_vectors, topic_similarity
from autolit.ranking.errors import RankingError
from autolit.ranking.prefilter import candidate_pool, cut, rank_pool, topic_terms
from autolit.ranking.select import Candidate, Selection, select

_RECENT_DAYS = 56


def run_recommend(
    db: Database, settings: Settings, llm: LLMProvider, *, depth: str, limit: int
) -> int:
    run_id, versions = _open_run(db, settings, depth)
    try:
        # 新舊版本各自初篩，只評估一次聯集。
        pools = {
            name: _prefilter(db, settings, version.params, run_id, name)
            for name, version in versions.items()
        }
        papers = get_papers(db, dict.fromkeys(pid for pool in pools.values() for pid in pool))
        results = evaluate_abstracts(db, settings, llm, papers)
        failed = _failures(settings, [p.id for p in papers], results)
        passed = [p for p in papers if p.id not in failed]
        if not passed:
            raise RankingError("沒有論文通過摘要評估")

        vectors = paper_vectors(db, settings, [p.id for p in passed])
        similarity, _ = topic_similarity(
            settings, vectors, topic_terms(settings, versions["active"].params)
        )
        candidates = {
            p.id: Candidate(
                p.id, results[p.id]["topic"], p.authors, vectors[p.id], similarity[p.id]
            )
            for p in passed
        }
        scores: dict[str, dict[int, float]] = {}
        orders: dict[str, list[int]] = {}
        for name, version in versions.items():
            own = {pid: results[pid] for pid in pools[name] if pid in candidates}
            scores[name] = _score(settings, version.params, own, vectors)
            orders[name] = _order(scores[name], own, pools[name])
        selection = select(
            candidates,
            orders["active"],
            settings.funnel,
            limit,
            _recent_vectors(db, settings),
            challenger=orders.get("candidate"),
            seed=run_id,
        )
        if not selection.picked:
            raise RankingError("通過評估的論文都與近 8 週的推薦過度相似")

        best = {**scores.get("candidate", {}), **scores["active"]}
        stats = {
            "prefilter": len(papers),
            "evaluated": len(results),
            "passed": len(passed),
            "recommended": len(selection.picked),
            "relaxed": selection.relaxed,
        }
        if "candidate" in versions:
            stats["candidate_version_id"] = versions["candidate"].id
        with db.tx():
            _record(db, run_id, "abstract", ((pid, None, why) for pid, why in failed.items()))
            _record(db, run_id, "abstract", ((pid, best.get(pid), None) for pid in candidates))
            _save(db, run_id, versions, selection, results, scores)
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


def _open_run(db: Database, settings: Settings, depth: str) -> tuple[int, dict[str, RankerVersion]]:
    """續跑同一種 depth 最近一次未完成的流程；太舊的不再續跑，避免推薦過期的候選。"""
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
            # 續跑時沿用開始時的版本，即使期間換過版本。
            versions = {"active": _version(db, last["ranker_version_id"])}
            if candidate_id := json.loads(last["stats"]).get("candidate_version_id"):
                versions["candidate"] = _version(db, candidate_id)
            return last["id"], versions
        db.execute(
            "UPDATE runs SET status = 'failed', error = '逾期未完成，已由新的執行取代' "
            "WHERE kind = 'recommend' AND depth = ? AND status = 'running'",
            (depth,),
        )
        versions = {"active": ranker_version(db, "active")}
        stats = {}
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


def _prefilter(
    db: Database, settings: Settings, params: RankerParams, run_id: int, name: str
) -> dict[int, float]:
    """回傳留下的論文與分數，依名次排序。續跑時沿用同一批候選。"""
    stage = "prefilter" if name == "active" else f"prefilter_{name}"
    query = (
        "SELECT paper_id, score FROM run_candidates WHERE run_id = ? AND stage = ? "
        "AND kept = 1 ORDER BY score DESC, paper_id"
    )
    if not (rows := db.all(query, (run_id, stage))):
        ranked = rank_pool(db, settings, params, candidate_pool(db, settings))
        if not ranked:
            raise RankingError("沒有可推薦的候選論文，請先抓取新論文")
        dropped = cut(ranked, settings.funnel.prefilter)
        with db.tx():
            _record(
                db, run_id, stage, ((r.paper_id, r.score, dropped.get(r.paper_id)) for r in ranked)
            )
        rows = db.all(query, (run_id, stage))
    return {row["paper_id"]: row["score"] for row in rows}


def _failures(
    settings: Settings, paper_ids: list[int], results: dict[int, dict[str, Any]]
) -> dict[int, str]:
    failed = {}
    for pid in paper_ids:
        result = results.get(pid)
        if result is None:
            failed[pid] = "模型未完成評估"
        elif result["relevance"] < settings.funnel.min_relevance:
            failed[pid] = f"主題相關度 {result['relevance']}，低於門檻"
        elif not result["grounded"]:
            failed[pid] = "依據不足：引句無法在原文中找到"
    return failed


def _score(
    settings: Settings,
    params: RankerParams,
    results: dict[int, dict[str, Any]],
    vectors: dict[int, np.ndarray],
) -> dict[int, float]:
    liking = None
    if params.preference and params.preference.embedding_model == settings.embedding.model:
        liking = params.preference.scores({pid: vectors[pid] for pid in results})
    return final_scores(results, params, liking)


def _order(
    scores: dict[int, float], results: dict[int, dict[str, Any]], prefilter: dict[int, float]
) -> list[int]:
    """同分時先看相關度，再看初篩分數。"""
    return sorted(
        scores, key=lambda pid: (-scores[pid], -results[pid]["relevance"], -prefilter[pid], pid)
    )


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


def _save(
    db: Database,
    run_id: int,
    versions: dict[str, RankerVersion],
    selection: Selection,
    results: dict[int, dict[str, Any]],
    scores: dict[str, dict[int, float]],
) -> None:
    _record(db, run_id, "select", ((pid, None, why) for pid, why in selection.rejected.items()))
    for position, pick in enumerate(selection.picked, start=1):
        pid, result = pick.paper_id, results[pick.paper_id]
        version = versions.get(pick.source or "")
        score = scores["candidate" if pick.source == "candidate" else "active"][pid]
        _record(db, run_id, "select", [(pid, score, None)])
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, score, reason_zh, "
            "evidence, ranker_version_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                pid,
                position,
                pick.slot,
                score,
                result["reason_zh"],
                json.dumps(result["evidence"], ensure_ascii=False),
                version.id if version else None,
            ),
        )
