"""M3 模型：Codex、Antigravity 與備援。

schema 要能同時用於各家模型：每個 object 都要設 additionalProperties: false，
並把所有欄位列入 required。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from autolit.core import LLMError, LLMProvider, Settings
from autolit.llm.antigravity import AntigravityProvider
from autolit.llm.codex import CodexProvider
from autolit.llm.ollama import OllamaProvider
from autolit.llm.paused import PausedProvider

PROVIDERS = {
    "codex": CodexProvider,
    "antigravity": AntigravityProvider,
    "ollama": OllamaProvider,
}

log = logging.getLogger("autolit.llm")
_models: dict[str, tuple[float, list[str]]] = {}


def get_llm(
    settings: Settings, role: Literal["primary", "screen", "expert", "fallback"]
) -> LLMProvider:
    """依設定建立模型。該角色沒有設定時丟出 LLMError。"""
    name = getattr(settings.llm, role)
    if not name:
        raise LLMError(f"沒有設定 {role} 模型")
    if name not in PROVIDERS:
        raise LLMError(f"不支援的模型來源：{name}（可用：{'、'.join(PROVIDERS)}）")
    if name in settings.llm.paused:
        return PausedProvider(settings, name)
    provider = PROVIDERS[name](settings)
    names = available(provider)
    if names and provider.model not in names:
        # 備用的也都停用時，用清單中的第一個（官方建議的模型），不讓系統停擺。
        backups = [m for m in settings.llm.backup_models.get(name, []) if m in names]
        chosen = (backups or names)[0]
        log.warning("%s 目前不能用，改用 %s", provider.model, chosen)
        provider.model = chosen
    return provider


def screener(settings: Settings) -> LLMProvider:
    """做摘要初篩的模型。沒有另外指定時就是主分析模型。"""
    if len(settings.llm.screeners) == 1:
        return get_llm(settings, "primary")
    effort = settings.llm.effort
    effort = effort | {"abstract": effort.get("screen", "medium")}
    changed = settings.llm.model_copy(update={"effort": effort})
    return get_llm(settings.model_copy(update={"llm": changed}), "screen")


def build(settings: Settings, name: str, model: str) -> LLMProvider:
    """指定來源與模型，不看各角色的設定。"""
    if name in settings.llm.paused:
        return PausedProvider(settings, name, model)
    models = {**settings.llm.models, name: model}
    changed = settings.llm.model_copy(update={"models": models})
    return PROVIDERS[name](settings.model_copy(update={"llm": changed}))


def available(provider: LLMProvider) -> list[str]:
    """方案內目前可用的模型。查詢不耗額度，一小時內不重查。查不到時回傳空的，照常使用設定的模型。"""
    if not hasattr(provider, "models"):
        return []
    checked, names = _models.get(provider.name, (float("-inf"), []))
    if time.monotonic() - checked > 3600:
        try:
            names = provider.models()
        except LLMError as exc:
            log.warning("無法讀取 %s 的模型清單：%s", provider.name, exc)
            names = []
        _models[provider.name] = (time.monotonic(), names)
    return names


def model_status(settings: Settings, provider: LLMProvider) -> dict[str, Any]:
    """目前使用的模型、是不是備用的，以及設定裡還沒看過的新模型。"""
    configured = settings.llm.models.get(provider.name) or provider.model
    known = settings.llm.known_models.get(provider.name, [])
    return {
        "provider": provider.name,
        "model": provider.model,
        "configured": configured,
        "fallback": provider.model != configured,
        "new_models": [m for m in available(provider) if m not in known] if known else [],
    }
