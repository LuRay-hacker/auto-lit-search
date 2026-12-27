"""M3 模型：Codex、Antigravity 與備援。"""

from __future__ import annotations

from typing import Literal

from autolit.core import LLMProvider, Settings


def get_llm(settings: Settings, role: Literal["primary", "reviewer", "fallback"]) -> LLMProvider:
    """依設定建立模型。該角色沒有設定時丟出 LLMError。"""
    raise NotImplementedError("模型模組尚未完成")
