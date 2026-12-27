"""每日模式的「一天」從清晨 5 點算起。

半夜還在用電腦時，不會先把白天的份做掉；雲端也已抓完當天的論文。
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

_START = timedelta(hours=5)


def day_of(moment: datetime) -> date:
    return (moment.astimezone() - _START).date()


def day_start(now: datetime | None = None) -> datetime:
    """這一天開始的時刻（UTC）。"""
    day = day_of(now or datetime.now(UTC))
    return (datetime(day.year, day.month, day.day).astimezone() + _START).astimezone(UTC)
