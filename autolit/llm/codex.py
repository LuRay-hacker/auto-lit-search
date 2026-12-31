"""ChatGPT 訂閱：透過官方 Codex CLI 呼叫。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from autolit.core import LLMError, LLMResult, NotLoggedIn, QuotaExhausted, Settings
from autolit.llm.process import clean_env, kill_tree, looks_like_quota, run
from autolit.llm.quota import MIN_REMAINING, QuotaGuard, QuotaWindow, from_timestamp

INSTALL_HINT = "npm install --prefix data/tools @openai/codex@0.180.0"
DEFAULT_MODEL = "gpt-6.3-astra"


def load_state(settings: Settings) -> dict[str, Any]:
    """自動更新的紀錄：目前用哪個資料夾、上次檢查的時間等。沒有紀錄時用最初安裝的版本。"""
    try:
        return json.loads(_state_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(settings: Settings, state: dict[str, Any]) -> None:
    path = _state_file(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    draft.replace(path)


def _state_file(settings: Settings) -> Path:
    return settings.data_dir / "tools" / "codex-update.json"


def executable(folder: Path) -> Path | None:
    """npm 安裝資料夾裡的執行檔。直接使用它，經過 .cmd 會多一層程序，中文路徑也較容易出錯。"""
    vendor = folder / "node_modules" / "@openai"
    # 有些版本把各平台的執行檔裝在主套件底下。
    for pattern in ("codex-*/vendor/*/bin/codex*", "codex/**/vendor/*/bin/codex*"):
        for path in sorted(vendor.glob(pattern)):
            if path.stem == "codex" and path.is_file():
                return path
    return None


def find_codex(settings: Settings) -> Path:
    tools = settings.data_dir / "tools"
    updated = load_state(settings).get("folder")
    for folder in ([tools / updated] if updated else []) + [tools]:
        if path := executable(folder):
            return path
    if found := shutil.which("codex.exe" if sys.platform == "win32" else "codex"):
        return Path(found)
    raise LLMError(f"找不到 Codex CLI，請在專案資料夾執行：{INSTALL_HINT}")


class CodexProvider:
    name = "codex"

    def __init__(self, settings: Settings, exe: Path | None = None) -> None:
        self.model = settings.llm.models.get("codex") or DEFAULT_MODEL
        self._effort = settings.llm.effort
        self._timeout = settings.llm.timeout_seconds
        self._exe = exe or find_codex(settings)
        self._quota = QuotaGuard(self.quota)
        self._account_ok = False

    def complete_json(self, prompt: str, schema: dict[str, Any], *, purpose: str = "") -> LLMResult:
        effort = self._effort.get(purpose, "medium")
        self._check_account()
        self._quota.check()
        started = time.monotonic()
        # 工作資料夾是空的，模型看不到專案內容。
        with tempfile.TemporaryDirectory(prefix="autolit-", ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp)
            (folder / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
            args = [
                str(self._exe), "exec", "--json", "--ephemeral", "--ignore-user-config",
                "--skip-git-repo-check", "--sandbox", "read-only", "--model", self.model,
                "--config", f'model_reasoning_effort="{effort}"',
                "--output-schema", str(folder / "schema.json"),
                "--output-last-message", str(folder / "answer.json"), "-",
            ]  # fmt: skip
            code, out, err = run(args, cwd=folder, timeout=self._timeout, stdin=prompt)
            answer = folder / "answer.json"
            text = answer.read_text(encoding="utf-8") if answer.exists() else ""
        usage, failure = _parse_events(out)
        if code != 0 or failure or not text.strip():
            message = failure or err.strip()[-300:] or "沒有回傳內容"
            # 額度可以用到 0，所以呼叫途中就可能用完。訊息認不出來時，再查一次額度確認。
            if looks_like_quota(message) or self._ran_out():
                raise QuotaExhausted(f"ChatGPT 額度已用完：{message[:300]}")
            raise LLMError(f"Codex 呼叫失敗：{message[:300]}")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("Codex 回傳的內容不是 JSON") from exc
        return LLMResult(
            data=data,
            provider=self.name,
            model=self.model,
            seconds=time.monotonic() - started,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            effort=effort,
        )

    def _ran_out(self) -> bool:
        try:
            return any(window.remaining <= window.stop for window in self.quota())
        except LLMError as exc:
            return exc.code == "quota"

    def _check_account(self) -> None:
        """只接受 ChatGPT 訂閱登入。用 API 金鑰登入時會按量計費，必須拒絕。"""
        if self._account_ok:
            return
        reply = _rpc(self._exe, "account/read", {"refreshToken": False})
        if "account" not in reply:
            raise LLMError("Codex 回傳的登入資料格式不如預期")
        account = reply["account"] or {"type": "apiKey"}
        kind = account.get("type") if isinstance(account, dict) else None
        if kind != "chatgpt" and "apikey" not in str(kind).lower().replace("_", ""):
            # 多半是欄位或名稱改了。照樣停止，但和沒登入分開，才會去找能用的新版。
            raise LLMError(f"認不出 Codex 的登入方式（{kind}），為避免產生費用而停止")
        if kind != "chatgpt":
            raise NotLoggedIn("Codex 沒有登入，或不是用 ChatGPT 訂閱登入，為避免產生費用而停止")
        self._account_ok = True

    def models(self) -> list[str]:
        reply = _rpc(self._exe, "model/list", {"includeHidden": False})
        return [m["model"] for m in reply.get("data", []) if isinstance(m, dict) and "model" in m]

    def quota(self) -> list[QuotaWindow]:
        try:
            return self._read_quota()
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise LLMError(f"Codex 回傳的額度格式不如預期：{exc!r}") from exc

    def _read_quota(self) -> list[QuotaWindow]:
        reply = _rpc(self._exe, "account/rateLimits/read")
        limits = reply.get("rateLimits") or {}
        # 官方明確表示帳號沒有付費點數可扣，用完就只會被拒絕，才可以用到 0。
        credits = limits.get("credits") or {}
        no_credits = (
            credits.get("hasCredits") is False
            and not credits.get("unlimited")
            and _is_zero(credits.get("balance"))
        )
        windows = []
        for key, name in (("primary", "ChatGPT 5 小時"), ("secondary", "ChatGPT 每週")):
            if window := limits.get(key):
                windows.append(
                    QuotaWindow(
                        name=name,
                        remaining=max(0.0, 1 - window["usedPercent"] / 100),
                        resets_at=from_timestamp(window.get("resetsAt")),
                        stop=0.0 if no_credits else MIN_REMAINING,
                    )
                )
        if reply.get("ordinaryUsageAllowed") is False or limits.get("rateLimitReachedType"):
            if not windows:
                raise QuotaExhausted("ChatGPT 方案內的額度已用完")
            # 照樣回傳兩個時段，才知道何時恢復。官方說用完了，就以剩最少的當作 0。
            min(windows, key=lambda window: window.remaining).remaining = 0.0
        # 兩個時段都可能是空值。少一個時，只有官方明確表示方案內仍可用、
        # 而且帳號沒有付費點數可扣，才繼續。
        elif len(windows) < 2 and not (reply.get("ordinaryUsageAllowed") is True and no_credits):
            raise LLMError("ChatGPT 回傳的額度不完整")
        return windows


def _is_zero(balance: Any) -> bool:
    """點數餘額是 0，或沒有回傳餘額。看不懂的內容當作有餘額。"""
    try:
        return balance is None or float(balance) == 0
    except (TypeError, ValueError):
        return False


def _parse_events(output: str) -> tuple[dict[str, Any], str | None]:
    usage: dict[str, Any] = {}
    failure = None
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed":
            # 重新連線等暫時錯誤也會產生 error 事件，最後完成就算成功。
            usage, failure = event.get("usage") or {}, None
        elif event.get("type") == "turn.failed":
            failure = str((event.get("error") or {}).get("message") or "未知錯誤")
        elif event.get("type") == "error":
            failure = str(event.get("message") or "未知錯誤")
    return usage, failure


def _rpc(
    exe: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 20
) -> dict[str, Any]:
    """向 Codex 的 app-server 查詢一次資料。"""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        process = subprocess.Popen(
            [str(exe), "app-server"],
            env=clean_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
    except OSError as exc:
        raise LLMError(f"無法啟動 Codex：{exc}") from exc
    timer = threading.Timer(timeout, process.kill)
    timer.start()
    try:
        client = {"name": "autolit", "title": "autolit", "version": "0.1"}
        for message in (
            {"id": 1, "method": "initialize", "params": {"clientInfo": client}},
            {"method": "initialized"},
            {"id": 2, "method": method, **({"params": params} if params else {})},
        ):
            process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(reply, dict) and reply.get("id") == 2:
                if "result" in reply:
                    return reply["result"]
                break
        raise LLMError("無法讀取 Codex 帳號狀態")
    except OSError as exc:
        raise LLMError("無法讀取 Codex 帳號狀態") from exc
    finally:
        timer.cancel()
        kill_tree(process)
