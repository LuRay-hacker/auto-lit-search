"""使用者暫停的模型。不執行它的程式，額度視為 0，依額度決定篇數的工作就會自動排隊。"""

from __future__ import annotations

from typing import Any

from autolit.core import LLMResult, QuotaExhausted, Settings
from autolit.llm.quota import QuotaWindow


class Paused(QuotaExhausted):
    code = "paused"


class PausedProvider:
    paused = True

    def __init__(self, settings: Settings, name: str, model: str | None = None) -> None:
        self.name = name
        self.model = model or settings.llm.models.get(name) or name

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        raise Paused(f"已暫停使用 {self.name}，恢復後會接著做")

    def quota(self) -> list[QuotaWindow]:
        return [QuotaWindow(name=name, remaining=0, stop=0) for name in ("每週", "5 小時")]


def is_paused(provider: object) -> bool:
    return getattr(provider, "paused", False)
