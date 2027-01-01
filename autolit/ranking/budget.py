"""依剩餘額度決定還能做多少。至少留一部分給使用者自己用。"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

from autolit.core import Database, LLMError, LLMProvider, Settings
from autolit.core.day import day_start

# 至少留這麼多額度給使用者。
LEAVE = 0.2
# 整個系統一週最多用掉多少。超過時放慢舊論文，不影響新論文。
WEEKLY_CAP = 0.5
# 實測每篇約用掉的額度，取較高的估計。2026-12-29：350 篇摘要平均約每週 0.029%、5 小時 0.19%，
# 可能含其他用量；5 篇全文約用掉每週 2%、5 小時 11%。
DEEP_COST = {"5 小時": 0.03, "每週": 0.0045}
ABSTRACT_COST = {"5 小時": 0.002, "每週": 0.0003}
# 2026-12-30 實測 170 篇專家判斷約用掉 Gemini 每週 2.2%，12-31 起約 5,200 篇論文審核約 63%。
# 5 小時的用量約是每週的 16 倍。
EXPERT_COST = {"5 小時": 0.002, "每週": 0.00015}
AUDIT_COST = {"5 小時": 0.002, "每週": 0.00013}
# 由 Gemini 做摘要初篩時每篇約用掉的額度，以及一天大約幾篇新論文。切換前再用實測值校正。
SCREEN_COST = {"5 小時": 0.004, "每週": 0.0003}
_NEW_A_DAY = 60
# 每日流程（審新論文、判斷當天推薦）一天要用的 Gemini 額度，比實測的約 0.8% 多留一些。
GEMINI_DAILY = {"5 小時": 0.25, "每週": 0.015}

# 重置後幾天內，也參考上一週的用量。
_EARLY = 3


def within_quota(
    llm: LLMProvider,
    wanted: int,
    cost: dict[str, float],
    reserved: dict[str, float] | None = None,
    leave: float = LEAVE,
) -> int:
    """剩餘額度夠做幾篇。reserved 是同一天其他工作還要用的額度，leave 是至少要留下的，
    不會低於停止線。

    查不到額度時不縮減，由模型層決定要不要停止。
    """
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        windows = []
    for window in windows:
        name = next((name for name in cost if name in window.name), None)
        if name is None:
            continue
        spare = window.remaining - max(leave, window.stop)
        if "每週" in window.name and window.resets_at:
            # 平均分給重置前的每一天，避免前幾天就用完。
            spare /= max(1, (window.resets_at - datetime.now(UTC)).total_seconds() / 86400)
        spare -= (reserved or {}).get(name, 0)
        wanted = min(wanted, max(0, int(spare / cost[name] + 1e-9)))
    return wanted


def _gemini_daily(name: str, settings: Settings | None) -> float:
    screens = settings is not None and len(settings.llm.screeners) > 1
    return GEMINI_DAILY[name] + (_NEW_A_DAY * SCREEN_COST[name] if screens else 0)


def bulk_limit(
    db: Database,
    llm: LLMProvider,
    wanted: int,
    cost: dict[str, float],
    now: datetime | None = None,
    settings: Settings | None = None,
) -> int:
    """審核舊論文等大量工作現在還能做幾篇。每週額度可以用完，但先留下重置前每日流程要用的。

    5 小時額度在下一次每日流程前不會重置時，也先留一次的份。查不到額度時不縮減，由模型層決定。
    """
    now = now or datetime.now(UTC)
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        return wanted
    done = db.one("SELECT max(started_at) FROM runs WHERE kind = 'daily' AND status = 'done'")[0]
    pending = not done or datetime.fromisoformat(done) < day_start(now)
    tomorrow = day_start(now) + timedelta(days=1)
    for window in windows:
        name = next((name for name in cost if name in window.name), None)
        if name is None:
            continue
        runs = int(pending)
        if window.resets_at:
            runs += max(0, math.ceil((window.resets_at - tomorrow).total_seconds() / 86400))
        if name == "5 小時":
            runs = min(runs, 1)
        spare = window.remaining - window.stop - runs * _gemini_daily(name, settings)
        wanted = min(wanted, max(0, int(spare / cost[name] + 1e-9)))
    return wanted


def screen_limit(llm: LLMProvider, wanted: int) -> int | None:
    """現在能初篩幾篇新論文，可以用到停止線。只是 5 小時額度不夠時回傳 None，代表等它重置。"""
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        return wanted  # 由模型層決定要不要停止
    afford = {
        name: int(max(0.0, w.remaining - w.stop) / cost + 1e-9)
        for w in windows
        for name, cost in SCREEN_COST.items()
        if name in w.name
    }
    week = afford.get("每週", wanted)
    if week >= 10 and afford.get("5 小時", wanted) < min(wanted, week, 10):
        return None
    return min(wanted, week)


def used_up(llm: LLMProvider) -> bool:
    """重新讀一次，確認額度真的到了停止線。讀不到時當作沒有。"""
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError as exc:
        return exc.code == "quota"
    return any(window.remaining <= window.stop for window in windows)


def new_papers_daily(settings: Settings) -> float:
    """每天的新論文最多用掉多少每週額度。"""
    daily = settings.daily
    return daily.evaluate * ABSTRACT_COST["每週"] + _others(daily) * DEEP_COST["每週"]


def leave(db: Database, settings: Settings, provider: str) -> float:
    """處理新論文時至少要留下多少額度。

    全速看舊論文的那一週，額度本來就會用到很低，不能再替使用者留 20%，否則新論文會讀不到全文。
    """
    if not settings.backlog.fast or provider != settings.llm.primary:
        return LEAVE
    recent = db.one(
        "SELECT EXISTS (SELECT 1 FROM evaluations e JOIN papers p ON p.id = e.paper_id "
        "WHERE p.backlog = 1 AND e.stage = 'abstract' AND e.provider = ? "
        "AND e.created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days'))",
        (provider,),
    )[0]
    return 0.0 if recent else LEAVE


def fast_share(
    settings: Settings, llm: LLMProvider, remaining: int, now: datetime | None = None
) -> dict[str, Any] | None:
    """全速時，現在還可以評估幾篇舊論文，以及預計看完的日期。沒有每週額度的資料時回傳 None。

    count 受兩個時段限制，week 只看每週的。每週留下重置前每天的新論文，
    5 小時的只有在明天的流程開始前不會重置時，才需要替新論文留。
    """
    now = now or datetime.now(UTC)
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        return None
    found = {
        name: next((w for w in windows if name in w.name and w.resets_at), None)
        for name in ABSTRACT_COST
    }
    weekly, short = found["每週"], found["5 小時"]
    if weekly is None:
        return None
    tomorrow = day_start(now) + timedelta(days=1)
    later = max(0, math.ceil((weekly.resets_at - tomorrow).total_seconds() / 86400))
    spare = weekly.remaining - weekly.stop - later * _new_papers("每週", settings)
    week = max(0, int(spare / ABSTRACT_COST["每週"] + 1e-9))
    count = week
    if short is not None:
        keep = _new_papers("5 小時", settings) if short.resets_at > tomorrow else 0.0
        spare = short.remaining - short.stop - keep
        count = min(count, max(0, int(spare / ABSTRACT_COST["5 小時"] + 1e-9)))
    return {"count": count, "week": week, "finish": _fast_finish(settings, weekly, week, remaining)}


def _fast_finish(settings: Settings, weekly: Any, week: int, remaining: int) -> datetime:
    """這次重置前看不完的，之後每週都用同樣的方式接著看。每天最多看滿三個 5 小時時段。"""
    daily = 3 * (1 - weekly.stop) / ABSTRACT_COST["5 小時"]
    full = 1 - weekly.stop - 7 * _new_papers("每週", settings)
    each = max(1.0, full / ABSTRACT_COST["每週"])
    if remaining <= week:
        return datetime.now(UTC) + timedelta(days=remaining / daily)
    weeks, rest = divmod(remaining - week, each)
    return weekly.resets_at + timedelta(days=7 * weeks + rest / daily)


def _new_papers(window: str, settings: Settings) -> float:
    """新論文積壓時，一天最多用掉多少額度。"""
    daily = settings.daily
    return daily.evaluate_most * ABSTRACT_COST[window] + _others(daily) * DEEP_COST[window]


def _others(daily: Any) -> int:
    # 除了讀全文，每天還有一次追蹤（follow_up），用量和讀一篇全文差不多。
    return daily.deep + 1


def old_papers_today(
    db: Database, settings: Settings, llm: LLMProvider, done: int, now: datetime | None = None
) -> int | None:
    """今天總共可以評估幾篇舊論文，done 是今天已經評估的。沒有每週額度的資料時回傳 None。

    先留下使用者的 20%、重置前每天新論文的用量，以及使用者平常的用量，剩下的平均分給每一天。
    系統一週的總用量也不超過 WEEKLY_CAP。
    """
    now = now or datetime.now(UTC)
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        return None
    window = next((w for w in windows if "每週" in w.name and w.resets_at), None)
    if window is None:
        return None
    left = max(0.0, (window.resets_at - now).total_seconds() / 86400)
    # 重置前還有幾個「一天」要開始。今天的新論文已經做完，不必再留。
    tomorrow = day_start(now) + timedelta(days=1)
    later = max(0, math.ceil((window.resets_at - tomorrow).total_seconds() / 86400))
    used = min(1 - window.remaining, _used(db, llm.name, window.resets_at - timedelta(days=7)))
    # 不是系統用掉的，就是使用者自己用的。
    own = max(0.0, 1 - window.remaining - used) / max(1.0, 7 - left)
    if 7 - left < _EARLY:
        # 剛重置時還看不出使用者的用量，先用上一週的，避免一開始多看舊論文。
        own = max(own, _own_last_week(db, llm.name, window))
    spare = min(window.remaining - LEAVE - own * left, WEEKLY_CAP - used)
    spare -= later * new_papers_daily(settings)
    cost = ABSTRACT_COST["每週"]
    return max(0, int((spare + done * cost) / (later + 1) / cost + 1e-9))


def _own_last_week(db: Database, provider: str, window: Any) -> float:
    """使用者上一週平均每天的用量，依當時最後一次記錄的剩餘額度推算。沒有紀錄時是 0。"""
    start = window.resets_at - timedelta(days=7)
    row = db.one(
        """
        SELECT json_extract(r.stats, '$.status.updated_at') AS at,
               json_extract(q.value, '$.remaining') AS remaining
        FROM runs r, json_each(r.stats, '$.status.quota') q
        WHERE json_extract(q.value, '$.provider') = :provider
          AND json_extract(q.value, '$.window') = :window
          AND abs(julianday(json_extract(q.value, '$.resets_at')) - julianday(:reset)) < 1
        ORDER BY at DESC LIMIT 1
        """,
        {"provider": provider, "window": window.name, "reset": start.isoformat()},
    )
    if not row:
        return 0.0
    at = datetime.fromisoformat(row["at"])
    used = _used(db, provider, start - timedelta(days=7), at)
    days = max(1.0, (at - start).total_seconds() / 86400 + 7)
    return max(0.0, 1 - row["remaining"] - used) / days


def _used(db: Database, provider: str, since: datetime, until: datetime | None = None) -> float:
    """系統在一段時間內大約用掉多少每週額度。摘要以外的呼叫都以讀一篇全文計算。"""
    period = [f"{moment:%Y-%m-%dT%H:%M:%SZ}" for moment in (since, until or datetime.now(UTC))]
    abstracts = db.one(
        "SELECT count(*) FROM evaluations WHERE stage = 'abstract' AND provider = ? "
        "AND created_at BETWEEN ? AND ?",
        (provider, *period),
    )[0]
    others = db.one(
        "SELECT count(*) FROM llm_calls WHERE provider = ? AND purpose <> 'abstract' "
        "AND created_at BETWEEN ? AND ?",
        (provider, *period),
    )[0]
    return abstracts * ABSTRACT_COST["每週"] + others * DEEP_COST["每週"]
