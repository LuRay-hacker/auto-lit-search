"""模型介面。實作放在 autolit/llm/，篩選與迭代模組只依賴這裡的型別。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import jsonschema
from pydantic import BaseModel

from autolit.core import activity
from autolit.core.db import Database


class LLMError(RuntimeError):
    """呼叫失敗或輸出不合格。code 是執行狀態中的原因代碼。"""

    code = "model"


class QuotaExhausted(LLMError):
    """額度用完。流程應保存進度並停止，等額度恢復後續跑。"""

    code = "quota"


class QuotaUnknown(QuotaExhausted):
    """讀不到額度。為避免產生費用，視同額度用完。"""

    code = "quota_unknown"


class NotLoggedIn(LLMError):
    """沒有登入，或登入方式會產生費用。要由使用者重新登入。"""

    code = "login"


class LLMResult(BaseModel):
    data: dict[str, Any]
    provider: str
    model: str
    seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    effort: str | None = None


class LLMProvider(Protocol):
    name: str
    # 實際使用的模型名稱，會寫入 evaluations.model。
    model: str

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        """回傳符合 schema 的 JSON。purpose 是步驟名稱，用來決定投入程度。失敗時丟出 LLMError 或 QuotaExhausted。"""
        ...


class FakeProvider:
    """測試用。reply 可以是固定結果、依提示產生結果的函式，或要丟出的錯誤。"""

    name = "fake"
    model = "fake-1"

    def __init__(self, reply: dict[str, Any] | Callable[[str], dict[str, Any]] | Exception):
        self.reply = reply
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        data = self.reply(prompt) if callable(self.reply) else self.reply
        return LLMResult(data=data, provider=self.name, model=self.model)


def complete_and_log(
    db: Database,
    llm: LLMProvider,
    prompt: str,
    schema: dict[str, Any],
    *,
    purpose: str,
    papers: Iterable[int] = (),
) -> LLMResult:
    """呼叫模型、驗證輸出並記錄用量。各模組一律透過這個函式呼叫模型。

    papers 是這次交給模型的論文編號，只用來顯示執行紀錄。
    """
    call = activity.Call(activity.folder_of(db), llm.name, llm.model, purpose, list(papers))
    call.start()
    started = time.monotonic()
    result: LLMResult | None = None
    error: Exception | None = None
    try:
        result = llm.complete_json(prompt, schema, purpose=purpose)
        jsonschema.validate(result.data, schema)
        return result
    except jsonschema.ValidationError as exc:
        error = LLMError(f"模型輸出不符合格式：{exc.message[:200]}")
        raise error from exc
    except Exception as exc:
        error = exc
        raise
    finally:
        seconds = time.monotonic() - started
        db.execute(
            "INSERT INTO llm_calls (provider, model, purpose, ok, seconds, input_tokens, "
            "output_tokens, effort, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                llm.name,
                result.model if result else llm.model,
                purpose,
                int(error is None and result is not None),
                seconds,
                result.input_tokens if result else None,
                result.output_tokens if result else None,
                result.effort if result else None,
                str(error)[:500] if error else None,
            ),
        )
        failure = str(error) or type(error).__name__ if error else None
        call.end(
            db,
            prompt=prompt,
            reply=result.data if result else None,
            error=failure if result or error else "已中斷",
            seconds=seconds,
            model=result.model if result else llm.model,
        )
