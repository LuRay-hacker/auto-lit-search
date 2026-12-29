"""訂閱額度。用量達停止線就停止，避免動用付費點數。無法確認額度時也停止。"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel

from autolit.core import LLMError, QuotaExhausted, QuotaUnknown

# 同時進行的呼叫會一起消耗額度（全文一篇約 2% 到 3%），所以要留足夠餘裕，不能碰到上限。
MIN_REMAINING = 0.10
_CACHE_SECONDS = 15


class QuotaWindow(BaseModel):
    name: str
    remaining: float  # 0 到 1
    resets_at: datetime | None = None
    # 剩多少就停止。確定帳號沒有付費點數可扣時，可以設成 0，用完為止。
    stop: float = MIN_REMAINING


class QuotaGuard:
    """呼叫前檢查額度。查不到就不呼叫，因為額度用完後可能會自動扣用付費點數。"""

    def __init__(self, read: Callable[[], list[QuotaWindow]]) -> None:
        self._read = read
        self._checked = float("-inf")
        self._windows: list[QuotaWindow] = []

    def check(self) -> None:
        if time.monotonic() - self._checked > _CACHE_SECONDS:
            self._windows = self._read_twice()
            self._checked = time.monotonic()
        for window in self._windows:
            if window.remaining <= window.stop:
                when = ""
                if window.resets_at:
                    when = f"，預計 {window.resets_at.astimezone():%m/%d %H:%M} 恢復"
                raise QuotaExhausted(f"{window.name}額度剩 {window.remaining:.0%}{when}")

    def _read_twice(self) -> list[QuotaWindow]:
        reason = "沒有回傳額度"
        for _ in range(2):
            try:
                if windows := self._read():
                    return windows
            except QuotaExhausted:
                raise
            except LLMError as exc:
                reason = str(exc)
        raise QuotaUnknown(f"無法確認訂閱額度，為避免產生費用而停止：{reason}")


def from_timestamp(value: float | None) -> datetime | None:
    return datetime.fromtimestamp(value, UTC) if value else None
