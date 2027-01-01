"""舊論文庫：分批評估摘要，不進每日推薦。看完後就沒有工作，不再使用額度。"""

from __future__ import annotations

import contextlib
import json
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
    excluded_papers,
    get_papers,
)
from autolit.core.day import day_of, day_start
from autolit.ranking import budget
from autolit.ranking.abstract_eval import BATCH_SIZE, evaluate_abstracts, responds
from autolit.ranking.prefilter import WAIT, rank_pool

# 一直評估失敗的論文，每天最多試一次，試過這麼多天就不再試，才有看完的一天。
_MAX_TRIES = 3
# 用最近幾天的實際速度估計完成日期。
_PACE_DAYS = 7


def _names(provider: str | tuple[str, ...]) -> str:
    return json.dumps([provider] if isinstance(provider, str) else list(provider))


def _sources(settings: Settings, llm: LLMProvider) -> tuple[str, ...]:
    """哪些來源評過就不必再評。初篩模型和主分析模型的結果互相承認。"""
    if llm.name in settings.llm.screeners:
        return settings.llm.readable
    return (llm.name, *settings.llm.accepted)


def waiting(db: Database, provider: str | tuple[str, ...]) -> list[int]:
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
              WHERE e.paper_id = p.id AND e.stage = 'abstract' AND e.provider IN (SELECT value FROM json_each(:provider))
          )
          AND NOT EXISTS (
              SELECT 1 FROM evaluation_failures x WHERE x.paper_id = p.id AND x.tries >= :tries
          )
        ORDER BY later DESC, p.id
        """,
        {
            "provider": _names(provider),
            "tries": _MAX_TRIES,
            "expired": f"{datetime.now(UTC) - WAIT:%Y-%m-%dT%H:%M:%SZ}",
        },
    )
    excluded = excluded_papers(db)
    return [row["id"] for row in rows if row["id"] not in excluded]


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
    screens = llm.name == settings.llm.screen != settings.llm.primary
    source = _sources(settings, llm)
    todo = [pid for pid in waiting(db, source) if pid not in failed]
    done = evaluated_on(db, llm.name, today)
    fast = (
        budget.fast_share(settings, llm, len(todo))
        if settings.backlog.fast and not screens
        else None
    )
    extra: dict[str, Any] = {}
    if screens:
        # 舊論文不限篇數，但先留下每日流程要用的額度。不夠時是正常的排隊。
        wanted = min(len(todo), settings.backlog.batch)
        limit = budget.bulk_limit(db, llm, wanted, budget.SCREEN_COST, settings=settings)
        daily = done + limit
    elif fast:
        daily = done + fast["week"]
        wanted = min(len(todo), settings.backlog.batch)
        limit = min(wanted, fast["count"])
        extra = {"finish_on": str(day_of(fast["finish"]))}
    else:
        share = budget.old_papers_today(db, settings, llm, done)
        daily = settings.backlog.daily if share is None else min(settings.backlog.daily, share)
        wanted = min(len(todo), max(0, daily - done), settings.backlog.batch)
        # 每週的額度已經在上面分配好，這裡只看 5 小時的。
        cost = {"5 小時": budget.ABSTRACT_COST["5 小時"]}
        limit = budget.within_quota(llm, wanted, cost) if wanted else 0
    # 全速時本來就會不斷用完 5 小時額度再等恢復，不算異常。
    short = not fast["week"] if fast else limit < wanted or not daily
    code = "quota" if short and not screens else None
    if not limit:
        return {"evaluated": 0, "limit": daily, "code": code} | extra
    chosen = _order(db, settings, todo, taste)[:limit]
    unanswered: set[int] = set()
    problem: LLMError | None = None
    try:
        evaluate_abstracts(db, settings, llm, get_papers(db, chosen), unanswered=unanswered)
    except QuotaExhausted as exc:
        # 已完成的都有存檔，其餘等額度恢復。
        problem = exc
        # 全速時用完是正常的。但額度其實還很多、模型卻說用完時，要顯示異常，才不會停住也沒人知道。
        if not fast or exc.code != "quota" or not budget.used_up(llm):
            code = exc.code
    except LLMError as exc:
        problem = exc
    missing = set(chosen) & set(waiting(db, source))
    if missing == set(chosen) and not isinstance(problem, QuotaExhausted):
        unanswered |= _stuck(db, settings, llm, sorted(missing))
        missing &= set(waiting(db, source))
    # 模型、網路或額度的問題會讓整批失敗，不是論文的問題，不計入失敗次數。
    _note_failures(db, unanswered & missing, today)
    if problem and not isinstance(problem, QuotaExhausted) and not unanswered:
        raise problem
    return {"evaluated": len(chosen) - len(missing), "limit": daily, "code": code} | extra


def _stuck(db: Database, settings: Settings, llm: LLMProvider, missing: list[int]) -> set[int]:
    """只剩幾篇、而且全部失敗時，分辨是論文的問題還是模型沒有回應。"""
    if len(missing) > BATCH_SIZE:
        return set()
    source = _sources(settings, llm)
    known = db.one(
        "SELECT max(paper_id) FROM evaluations WHERE stage = 'abstract' "
        "AND provider IN (SELECT value FROM json_each(?))",
        (_names(source),),
    )[0]
    try:
        if not known or not responds(db, settings, llm, get_papers(db, [known])[0]):
            return set()
        if len(missing) == 1:
            return set(missing)
        # 模型正常，表示其中有論文會讓整批失敗，改成一篇一篇試。
        for paper in get_papers(db, missing):
            with contextlib.suppress(LLMError):
                evaluate_abstracts(db, settings, llm, [paper])
        works = responds(db, settings, llm, get_papers(db, [known])[0])
    except QuotaExhausted:
        return set()
    return set(missing) & set(waiting(db, source)) if works else set()


def _note_failures(db: Database, papers: set[int], today: date) -> None:
    with db.tx():
        for pid in papers:
            db.execute(
                "INSERT INTO evaluation_failures (paper_id, last_on) VALUES (?, ?) "
                "ON CONFLICT (paper_id) DO UPDATE "
                "SET tries = tries + 1, last_on = excluded.last_on",
                (pid, str(today)),
            )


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
    excluded = excluded_papers(db)
    return [row["id"] for row in rows if row["id"] not in excluded]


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


def evaluated_on(db: Database, provider: str | tuple[str, ...], day: date, days: int = 1) -> int:
    """從某一天起的 days 天內，評估了幾篇舊論文。每天從清晨 5 點起算。"""
    start = day_start(datetime(day.year, day.month, day.day, 12).astimezone())
    return db.one(
        "SELECT count(*) FROM evaluations e JOIN papers p ON p.id = e.paper_id "
        "WHERE e.stage = 'abstract' AND p.backlog = 1 "
        "AND e.provider IN (SELECT value FROM json_each(?)) "
        "AND e.created_at >= ? AND e.created_at < ?",
        (
            _names(provider),
            f"{start.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}",
            f"{(start + timedelta(days=days)).astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}",
        ),
    )[0]


def progress(
    db: Database,
    settings: Settings,
    provider: str | tuple[str, ...],
    limit: int | None = None,
    finish_on: str | None = None,
) -> dict[str, Any]:
    """剩餘篇數與預計完成日期。limit 是依額度算出的今天名額，finish_on 是全速時算好的日期。"""
    if limit is None:
        limit = settings.backlog.daily
    today = day_of(datetime.now(UTC))
    remaining = len(waiting(db, provider))
    done = evaluated_on(db, provider, today)
    pace = _pace(db, settings, provider, today)
    days = finish = None
    if not remaining:
        days = 0
    elif finish_on:
        finish = max(finish_on, str(today))
        days = (date.fromisoformat(finish) - today).days
    elif pace:
        # 今天剩下的名額也算進去。
        after = remaining - max(0, limit - done)
        days = max(0, math.ceil(after / pace))
        finish = (today + timedelta(days=days)).isoformat()
    return {
        "remaining": remaining,
        "evaluated": done,
        "limit": limit if remaining else 0,
        "days_left": days,
        "finish_on": finish,
    }


def _pace(db: Database, settings: Settings, provider: str | tuple[str, ...], today: date) -> float:
    """每天大約看幾篇。有三天以上的紀錄時用實際速度，電腦沒開或額度不足的日子也算進去。"""
    # 還沒有實際紀錄時，依一週的總用量上限扣掉新論文來估計。
    spare = budget.WEEKLY_CAP / 7 - budget.new_papers_daily(settings)
    planned = min(settings.backlog.daily, max(1, int(spare / budget.ABSTRACT_COST["每週"])))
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
    return min(settings.backlog.daily, done / days)
