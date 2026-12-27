"""M3 模型：Codex、Antigravity 與備援。

schema 要能同時用於各家模型：每個 object 都要設 additionalProperties: false，
並把所有欄位列入 required。
"""

from __future__ import annotations

from typing import Literal

from autolit.core import LLMError, LLMProvider, Settings
from autolit.llm.antigravity import AntigravityProvider
from autolit.llm.codex import CodexProvider
from autolit.llm.ollama import OllamaProvider

PROVIDERS = {
    "codex": CodexProvider,
    "antigravity": AntigravityProvider,
    "ollama": OllamaProvider,
}


def get_llm(settings: Settings, role: Literal["primary", "reviewer", "fallback"]) -> LLMProvider:
    """依設定建立模型。該角色沒有設定時丟出 LLMError。"""
    name = getattr(settings.llm, role)
    if not name:
        raise LLMError(f"沒有設定 {role} 模型")
    if name not in PROVIDERS:
        raise LLMError(f"不支援的模型來源：{name}（可用：{'、'.join(PROVIDERS)}）")
    return PROVIDERS[name](settings)
