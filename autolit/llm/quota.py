"""訂閱額度。用量達上限前就停止，避免動用付費點數。"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel

from autolit.core import LLMError, QuotaExhausted

MIN_REMAINING = 0.03
_CACHE_SECONDS = 60


class QuotaWindow(BaseModel):
    name: str
    remaining: float  # 0 到 1
    resets_at: datetime | None = None


class QuotaGuard:
    """呼叫前檢查額度。查詢失敗不阻擋執行，由實際呼叫回報錯誤。"""

    def __init__(self, read: Callable[[], list[QuotaWindow]]) -> None:
        self._read = read
        self._checked = float("-inf")
        self._windows: list[QuotaWindow] = []

    def check(self) -> None:
        if time.monotonic() - self._checked > _CACHE_SECONDS:
            try:
                self._windows = self._read()
            except LLMError:
                self._windows = []
            self._checked = time.monotonic()
        for window in self._windows:
            if window.remaining <= MIN_REMAINING:
                when = ""
                if window.resets_at:
                    when = f"，預計 {window.resets_at.astimezone():%m/%d %H:%M} 恢復"
                raise QuotaExhausted(f"{window.name}額度剩 {window.remaining:.0%}{when}")


def from_timestamp(value: float | None) -> datetime | None:
    return datetime.fromtimestamp(value, UTC) if value else None
