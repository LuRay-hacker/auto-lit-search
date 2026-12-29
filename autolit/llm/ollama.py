"""本地備援：Ollama。使用前要先用標記集確認品質。"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from autolit.core import LLMError, LLMResult, Settings


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        model = settings.llm.models.get("ollama")
        if not model:
            raise LLMError("使用 Ollama 前，請先在 llm.models.ollama 指定模型")
        self.model = model
        self._url = settings.embedding.base_url.rstrip("/") + "/api/chat"
        self._timeout = settings.llm.timeout_seconds

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        started = time.monotonic()
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "stream": False,
            # 實測先思考再回答較接近 AI 專家的判斷。
            "think": True,
            "options": {"temperature": 0, "num_ctx": 32768},
        }
        try:
            response = httpx.post(self._url, json=body, timeout=self._timeout)
            response.raise_for_status()
            reply = response.json()
            data = json.loads(reply["message"]["content"])
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise LLMError(f"Ollama 呼叫失敗：{exc}") from exc
        return LLMResult(
            data=data,
            provider=self.name,
            model=self.model,
            seconds=time.monotonic() - started,
            input_tokens=reply.get("prompt_eval_count"),
            output_tokens=reply.get("eval_count"),
        )
