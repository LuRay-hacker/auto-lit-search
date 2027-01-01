"""Google AI 訂閱：透過官方 Antigravity CLI 呼叫。"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from autolit.core import LLMError, LLMResult, QuotaExhausted, Settings
from autolit.llm.process import looks_like_quota, run
from autolit.llm.quota import MIN_REMAINING, QuotaGuard, QuotaWindow

DEFAULT_MODEL = "gemini-4-neon"
# 只用方案內的額度，不扣 Google AI 點數。這個設定只影響本次呼叫，不改使用者的設定。
NO_CREDITS = json.dumps({"useG1Credits": False})
# 模型偶爾會想執行指令，無人值守時會被拒絕而沒有結果。不放寬權限，改為要求直接作答並重試一次。
_NO_TOOLS = "請直接依下方內容作答，不要執行指令、讀寫檔案、上網或使用其他工具。\n\n"


def find_agy() -> Path:
    if found := shutil.which("agy"):
        return Path(found)
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin" / "agy.exe"
    if local.is_file():
        return local
    raise LLMError("找不到 Antigravity CLI（agy）")


class AntigravityProvider:
    name = "antigravity"

    def __init__(self, settings: Settings) -> None:
        self.model = settings.llm.models.get("antigravity") or DEFAULT_MODEL
        self._effort = settings.llm.effort
        self._timeout = settings.llm.timeout_seconds
        self._exe = find_agy()
        self._quota = QuotaGuard(self.quota)

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        effort = self._effort.get(purpose, "medium")
        try:
            return self._ask(_NO_TOOLS + prompt, schema, effort)
        except LLMError as exc:
            if "auto-denied" not in str(exc):
                raise
        return self._ask(_NO_TOOLS + prompt, schema, effort)

    def _ask(self, prompt: str, schema: dict[str, Any], effort: str) -> LLMResult:
        self._quota.check()
        started = time.monotonic()
        # 全文提示會超過 Windows 命令列長度上限，所以從標準輸入傳入。
        message = {"event": "user", "message": {"content": prompt}}
        with tempfile.TemporaryDirectory(prefix="autolit-", ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp)
            (folder / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
            args = [
                str(self._exe), "--mode", "plan", "--sandbox",
                "--model", f"{self.model}-{effort}",
                "--settings", NO_CREDITS,
                "--input-format", "stream-json", "--output-format", "stream-json",
                "--json-schema", str(folder / "schema.json"),
                "--print-timeout", f"{self._timeout}s",
            ]  # fmt: skip
            _, out, err = run(
                args,
                cwd=folder,
                timeout=self._timeout + 15,
                stdin=json.dumps(message, ensure_ascii=False) + "\n",
            )
        result = _final_result(out)
        data = result.get("structured_output")
        # 工具被拒絕時 CLI 仍回報成功，因此以有沒有結構化結果為準。
        if result.get("status") != "SUCCESS" or not isinstance(data, dict):
            reason = str(result.get("error") or err.strip()[-300:] or "沒有回傳結構化結果")
            kind = QuotaExhausted if looks_like_quota(reason) else LLMError
            raise kind(f"Antigravity 呼叫失敗：{reason[:300]}")
        usage = result.get("usage") or {}
        return LLMResult(
            data=data,
            provider=self.name,
            model=self.model,
            seconds=time.monotonic() - started,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            effort=effort,
        )

    def models(self) -> list[str]:
        """Gemini 系列的名稱，不含投入程度。"""
        out = self._list_models()
        found = re.findall(r"(?m)^(gemini-[\w.-]+)-(?:low|medium|high)\s", out)
        return list(dict.fromkeys(found))

    def offers(self, purpose: str) -> bool:
        """方案內有沒有這個步驟要用的模型與投入程度。查不到清單時丟出 LLMError。"""
        out = self._list_models()
        if not re.search(r"(?m)^gemini-", out):
            raise LLMError("無法讀取 Antigravity 的模型清單")
        wanted = f"{self.model}-{self._effort.get(purpose, 'medium')}"
        return any(line.split()[:1] == [wanted] for line in out.splitlines())

    def _list_models(self) -> str:
        with tempfile.TemporaryDirectory(prefix="autolit-", ignore_cleanup_errors=True) as tmp:
            return run([str(self._exe), "models"], cwd=Path(tmp), timeout=30)[1]

    def quota(self) -> list[QuotaWindow]:
        with tempfile.TemporaryDirectory(prefix="autolit-", ignore_cleanup_errors=True) as tmp:
            _, out, _ = run([str(self._exe), "usage", "--json"], cwd=Path(tmp), timeout=30)
        try:
            groups = json.loads(out)["command"]["data"]["groups"]
            return [
                QuotaWindow(
                    name="Gemini 每週" if bucket["window"] == "weekly" else "Gemini 5 小時",
                    remaining=bucket["remaining_fraction"],
                    resets_at=datetime.fromisoformat(bucket["reset_time"])
                    if bucket.get("reset_time")
                    else None,
                    # 已關閉扣點數（NO_CREDITS），每週額度用完只會被拒絕，可以用到 0。
                    stop=0.0 if bucket["window"] == "weekly" else MIN_REMAINING,
                )
                for group in groups
                if group["name"].startswith("Gemini")
                for bucket in group["buckets"]
            ]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("無法讀取 Antigravity 額度") from exc


def _final_result(output: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            result = event.get("result") or {}
    return result
