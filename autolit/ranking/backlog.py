"""舊論文庫：分批評估摘要，不進每日推薦。看完後就沒有工作，不再使用額度。"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from typing import Any

from autolit.core import (
    Database,
    LLMError,
    LLMProvider,
    Preference,
    QuotaExhausted,
    RankerParams,
    Settings,
    get_papers,
    withdrawn_papers,
)
from autolit.core.day import day_of, day_start
from autolit.ranking import budget
from autolit.ranking.abstract_eval import evaluate_abstracts
from autolit.ranking.prefilter import WAIT, rank_pool

# 一直評估失敗的論文，每天最多試一次，試過這麼多天就不再試，才有看完的一天。
_MAX_TRIES = 3
# 用最近幾天的實際速度估計完成日期。
_PACE_DAYS = 7


def waiting(db: Database, provider: str) -> list[int]:
    """還沒評估的舊論文，使用者標成稍後讀的排在最前面。

    等太久而錯過每日推薦的新論文也在這裡補上，不會漏看。換模型或改提示後，已評估過的不重做。
    """
    rows = db.all(
        """
        SELECT p.id, coalesce(f.reading_state = 'later', 0) AS later FROM papers p
        LEFT JOIN latest_feedback f ON f.paper_id = p.id
        WHERE coalesce(p.abstract, '') <> ''
          AND (p.backlog = 1 OR f.reading_state = 'later' OR p.created_at < :expired)
          AND NOT EXISTS (
              SELECT 1 FROM evaluations e
              WHERE e.paper_id = p.id AND e.stage = 'abstract' AND e.provider = :provider
          )
          AND NOT EXISTS (
              SELECT 1 FROM evaluation_failures x WHERE x.paper_id = p.id AND x.tries >= :tries
          )
        ORDER BY later DESC, p.id
        """,
        {
            "provider": provider,
            "tries": _MAX_TRIES,
            "expired": f"{datetime.now(UTC) - WAIT:%Y-%m-%dT%H:%M:%SZ}",
        },
    )
    withdrawn = withdrawn_papers(db)
    return [row["id"] for row in rows if row["id"] not in withdrawn]


def evaluate(
    db: Database, settings: Settings, llm: LLMProvider, taste: Preference | None = None
) -> dict[str, Any]:
    """評估下一批，回傳這次的篇數。額度不足時自動縮減。"""
    today = day_of(datetime.now(UTC))
    failed = {
        row["paper_id"]
        for row in db.all(
            "SELECT paper_id FROM evaluation_failures WHERE last_on = ?", (str(today),)
        )
    }
    todo = [pid for pid in waiting(db, llm.name) if pid not in failed]
    left = max(0, settings.backlog.daily - evaluated_on(db, llm.name, today))
    wanted = min(len(todo), left, settings.backlog.batch)
    limit = budget.within_quota(llm, wanted, budget.ABSTRACT_COST) if wanted else 0
    code = "quota" if limit < wanted else None
    if not limit:
        return {"evaluated": 0, "code": code}
    chosen = _order(db, settings, todo, taste)[:limit]
    try:
        evaluate_abstracts(db, settings, llm, get_papers(db, chosen))
    except QuotaExhausted as exc:
        # 已完成的都有存檔，其餘等額度恢復。不是論文的問題，不計入失敗次數。
        missing = set(chosen) & set(waiting(db, llm.name))
        return {"evaluated": len(chosen) - len(missing), "code": exc.code}
    except LLMError:
        _note_failures(db, llm.name, chosen, today)
        raise
    missing = _note_failures(db, llm.name, chosen, today)
    return {"evaluated": len(chosen) - len(missing), "code": code}


def _note_failures(db: Database, provider: str, chosen: list[int], today: date) -> set[int]:
    """記下這次沒有結果的論文。模型整天都沒有回應時不計，那不是論文的問題。"""
    missing = set(chosen) & set(waiting(db, provider))
    works = db.one(
        "SELECT EXISTS (SELECT 1 FROM evaluations WHERE stage = 'abstract' AND provider = ? "
        "AND created_at > ?)",
        (provider, f"{datetime.now(UTC) - timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}"),
    )[0]
    if works:
        with db.tx():
            for pid in missing:
                db.execute(
                    "INSERT INTO evaluation_failures (paper_id, last_on) VALUES (?, ?) "
                    "ON CONFLICT (paper_id) DO UPDATE "
                    "SET tries = tries + 1, last_on = excluded.last_on",
                    (pid, str(today)),
                )
    return missing


def to_judge(db: Database, settings: Settings) -> list[int]:
    """評分達到精選門檻、還沒有人判斷過的舊論文，分數高的在前。條件要和網頁的精選一致。"""
    rows = db.all(
        """
        SELECT p.id FROM papers p JOIN evaluations e ON e.id = (
            SELECT id FROM evaluations WHERE paper_id = p.id AND stage = 'abstract'
            ORDER BY provider = :provider DESC, id DESC LIMIT 1
        )
        LEFT JOIN latest_feedback f ON f.paper_id = p.id
        WHERE p.backlog = 1 AND f.worth_reading IS NULL
          AND coalesce(f.reading_state, '') <> 'read'
          AND json_extract(e.result, '$.grounded')
          AND json_extract(e.result, '$.novelty') + json_extract(e.result, '$.extension') >= :least
          AND json_extract(e.result, '$.relevance') >= :relevance
        ORDER BY json_extract(e.result, '$.novelty') + json_extract(e.result, '$.extension') DESC,
            p.id
        """,
        {
            "provider": settings.llm.primary,
            "least": settings.backlog.min_quality,
            "relevance": settings.funnel.min_relevance,
        },
    )
    withdrawn = withdrawn_papers(db)
    return [row["id"] for row in rows if row["id"] not in withdrawn]


def _order(
    db: Database, settings: Settings, todo: list[int], taste: Preference | None
) -> list[int]:
    """稍後讀的優先，其次是較新的年份，同一年依主題與偏好排序。"""
    later = {
        row["paper_id"]
        for row in db.all("SELECT paper_id FROM latest_feedback WHERE reading_state = 'later'")
    }
    papers = {p.id: p for p in get_papers(db, todo)}
    ranked = rank_pool(db, settings, RankerParams(preference=taste), todo)
    place = {r.paper_id: index for index, r in enumerate(ranked)}

    def year(pid: int) -> int:
        paper = papers[pid]
        return paper.year or (paper.published_at.year if paper.published_at else 0)

    return sorted(todo, key=lambda pid: (pid not in later, -year(pid), place.get(pid, len(place))))


def evaluated_on(db: Database, provider: str, day: date, days: int = 1) -> int:
    """從某一天起的 days 天內，評估了幾篇舊論文。每天從清晨 5 點起算。"""
    start = day_start(datetime(day.year, day.month, day.day, 12).astimezone())
    return db.one(
        "SELECT count(*) FROM evaluations e JOIN papers p ON p.id = e.paper_id "
        "WHERE e.stage = 'abstract' AND e.provider = ? AND p.backlog = 1 "
        "AND e.created_at >= ? AND e.created_at < ?",
        (
            provider,
            f"{start.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}",
            f"{(start + timedelta(days=days)).astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}",
        ),
    )[0]


def progress(db: Database, settings: Settings, provider: str) -> dict[str, Any]:
    """剩餘篇數與預計完成日期。"""
    today = day_of(datetime.now(UTC))
    remaining = len(waiting(db, provider))
    done = evaluated_on(db, provider, today)
    pace = _pace(db, settings, provider, today)
    days = finish = None
    if not remaining:
        days = 0
    elif pace:
        # 今天剩下的名額也算進去。
        after = remaining - max(0, settings.backlog.daily - done)
        days = max(0, math.ceil(after / pace))
        finish = (today + timedelta(days=days)).isoformat()
    return {
        "remaining": remaining,
        "evaluated": done,
        "limit": settings.backlog.daily if remaining else 0,
        "days_left": days,
        "finish_on": finish,
    }


def _pace(db: Database, settings: Settings, provider: str, today: date) -> float:
    """每天大約看幾篇。有三天以上的紀錄時用實際速度，電腦沒開或額度不足的日子也算進去。"""
    planned = settings.backlog.daily
    first = db.one(
        "SELECT min(started_at) FROM runs WHERE kind = 'daily' "
        "AND json_extract(stats, '$.steps.backlog.result') IS NOT NULL"
    )[0]
    if not first:
        return planned
    days = min(_PACE_DAYS, (today - day_of(datetime.fromisoformat(first))).days)
    if days < 3:
        return planned
    done = evaluated_on(db, provider, today - timedelta(days=days), days)
    return min(planned, done / days)
