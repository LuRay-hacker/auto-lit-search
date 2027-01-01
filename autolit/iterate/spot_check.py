"""初篩交給另一個模型後，主分析模型每週重評幾篇被篩掉的論文，確認沒有漏掉好論文。

重評後以主分析模型的分數為準。達到門檻的會回到候選，隔天的每日推薦就會考慮。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from autolit.core import Database, LLMProvider, Settings, excluded_papers, get_papers
from autolit.core.day import day_of

COUNT = 10
_EVERY = timedelta(days=7)
# 連續這麼多次都沒有漏掉時，改成四週一次。
_CALM = 4
_CALM_EVERY = timedelta(days=28)
_QUALITY = "json_extract(e.result, '$.novelty') + json_extract(e.result, '$.extension')"


def _past(db: Database) -> list[dict[str, Any]]:
    rows = db.all(
        "SELECT started_at, json_extract(stats, '$.steps.spot_check.result') AS result FROM runs "
        "WHERE json_extract(stats, '$.steps.spot_check.result.checked') > 0 "
        "ORDER BY id DESC LIMIT ?",
        (_CALM,),
    )
    return [{"at": row["started_at"]} | json.loads(row["result"]) for row in rows]


def due(db: Database, settings: Settings, *, now: datetime | None = None) -> bool:
    if len(settings.llm.screeners) == 1:
        return False
    past = _past(db)
    if past:
        calm = len(past) == _CALM and not any(item["missed"] for item in past)
        last = day_of(datetime.fromisoformat(past[0]["at"]))
        if day_of(now or datetime.now(UTC)) - last < (_CALM_EVERY if calm else _EVERY):
            return False
    return bool(_rejected(db, settings))


def _shift(db: Database) -> float:
    """每日推薦比較的是全文的尺度，摘要分數要先加減這麼多。"""
    row = db.one(
        "SELECT json_extract(stats, '$.abstract_shift') AS shift FROM runs "
        "WHERE kind = 'recommend' AND status = 'done' ORDER BY id DESC LIMIT 1"
    )
    return (row["shift"] if row else None) or 0.0


def _rejected(db: Database, settings: Settings) -> list[int]:
    """最近一週只由初篩模型評過、沒達到每日推薦門檻的新論文，最接近門檻的在前。"""
    rows = db.all(
        f"""
        SELECT p.id FROM papers p JOIN evaluations e ON e.paper_id = p.id
        WHERE e.stage = 'abstract' AND e.provider = :screen AND p.backlog = 0
          AND e.created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days')
          AND ({_QUALITY} < :least
               OR json_extract(e.result, '$.relevance') < :relevance)
          AND NOT EXISTS (SELECT 1 FROM evaluations x WHERE x.paper_id = p.id
                          AND x.provider = :primary)
          AND NOT EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id)
          AND NOT EXISTS (SELECT 1 FROM latest_feedback f WHERE f.paper_id = p.id)
        GROUP BY p.id
        ORDER BY max(0, :least - ({_QUALITY}))
            + max(0, :relevance - json_extract(e.result, '$.relevance')), p.id DESC
        """,
        {
            "screen": settings.llm.screen,
            "primary": settings.llm.primary,
            "least": settings.daily.min_quality - _shift(db),
            "relevance": settings.funnel.min_relevance,
        },
    )
    excluded = excluded_papers(db)
    return [row["id"] for row in rows if row["id"] not in excluded][:COUNT]


def check(db: Database, settings: Settings, llm: LLMProvider) -> dict[str, Any]:
    """missed 是主分析模型認為其實達到門檻的篇數，gap 是它平均比初篩模型多給幾分。"""
    from autolit.ranking.abstract_eval import evaluate_abstracts

    ids = _rejected(db, settings)
    before = {
        row["paper_id"]: json.loads(row["result"])
        for row in db.all(
            "SELECT paper_id, result FROM evaluations WHERE stage = 'abstract' AND provider = ? "
            "AND paper_id IN (SELECT value FROM json_each(?)) ORDER BY id",
            (settings.llm.screen, json.dumps(ids)),
        )
    }
    after = evaluate_abstracts(db, settings, llm, get_papers(db, ids))
    least = settings.daily.min_quality - _shift(db)
    missed = [
        pid
        for pid, result in after.items()
        if result["grounded"]
        and result["relevance"] >= settings.funnel.min_relevance
        and _quality(result) >= least
    ]
    gaps = [_quality(after[pid]) - _quality(before[pid]) for pid in after]
    return {
        "checked": len(after),
        "missed": len(missed),
        "papers": missed,
        "gap": round(sum(gaps) / len(gaps), 2) if gaps else 0.0,
    }


def _quality(result: dict[str, Any]) -> float:
    return result["novelty"] + result["extension"]
