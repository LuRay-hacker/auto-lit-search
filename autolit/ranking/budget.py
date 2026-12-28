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
# 實測每篇約用掉的額度，取較高的估計。2026-12-28：47 篇摘要用掉每週 2%，12 篇全文 3%。
DEEP_COST = {"5 小時": 0.03, "每週": 0.0035}
ABSTRACT_COST = {"5 小時": 0.002, "每週": 0.0005}
EXPERT_COST = {"5 小時": 0.001, "每週": 0.0003}


# 重置後幾天內，也參考上一週的用量。
_EARLY = 3


def within_quota(
    llm: LLMProvider, wanted: int, cost: dict[str, float], reserved: dict[str, float] | None = None
) -> int:
    """剩餘額度夠做幾篇。reserved 是同一天其他工作還要用的額度。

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
        spare = window.remaining - LEAVE
        if "每週" in window.name and window.resets_at:
            # 平均分給重置前的每一天，避免前幾天就用完。
            spare /= max(1, (window.resets_at - datetime.now(UTC)).total_seconds() / 86400)
        spare -= (reserved or {}).get(name, 0)
        wanted = min(wanted, max(0, int(spare / cost[name] + 1e-9)))
    return wanted


def new_papers_daily(settings: Settings) -> float:
    """每天的新論文最多用掉多少每週額度。"""
    daily = settings.daily
    return daily.evaluate * ABSTRACT_COST["每週"] + daily.deep * DEEP_COST["每週"]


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
