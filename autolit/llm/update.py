"""Codex CLI 自動更新：新版先裝在另外的資料夾，通過測試才換上，換上後不能用就換回舊版。

平常只在流程的最後、沒有呼叫模型時執行；推薦因 Codex 失敗時也會立刻檢查。正在使用的版本不會被覆蓋。
Antigravity CLI 由 Google 自動更新，不在這裡處理。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from autolit.core import Database, LLMError, QuotaExhausted, Settings, complete_and_log
from autolit.core.day import day_of
from autolit.llm import codex
from autolit.llm.process import clean_env, looks_like_quota
from autolit.llm.quota import MIN_REMAINING

log = logging.getLogger("autolit.llm")
PACKAGE = "@openai/codex"
# 多久檢查一次，以及新版至少要公開幾天。剛公開的版本較可能有問題。
_EVERY = timedelta(days=7)
_SETTLED = timedelta(days=3)
# 換上後這段時間內完全不能用，就換回舊版。
_TRIAL = timedelta(days=7)
_VERSION = re.compile(r"\d+\.\d+\.\d+")

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sum": {"type": "integer"}},
    "required": ["sum"],
    "additionalProperties": False,
}


def codex_update(
    db: Database, settings: Settings, *, now: datetime | None = None
) -> dict[str, Any] | None:
    """需要時檢查並更新。回傳這次做了什麼，沒有輪到時回傳 None。"""
    now = now or datetime.now(UTC)
    state = codex.load_state(settings)
    if state.get("checked") and now - datetime.fromisoformat(state["checked"]) < _EVERY:
        return None
    state["checked"] = _stamp(now)
    codex.save_state(settings, state)
    current = _installed(codex.find_codex(settings))
    latest = _latest(now)
    if latest is None or _key(latest) <= _key(current) or latest in state.get("rejected", []):
        return {"version": current, "updated": False}
    result = _change(db, settings, state, current, latest, now)
    if result.get("waiting"):
        # 不是新版的問題，明天再試。
        state.pop("checked")
        codex.save_state(settings, state)
    return result


def repair(
    db: Database, settings: Settings, *, now: datetime | None = None
) -> dict[str, Any] | None:
    """推薦因 Codex 失敗時，立刻找能用的新版，每天最多一次。回傳這次做了什麼。

    現有版本已經不能用，所以剛公開的版本也可以試，現有版本讀不到額度也照樣下載。
    """
    now = now or datetime.now(UTC)
    state = codex.load_state(settings)
    today = str(day_of(now))
    if state.get("repaired") == today:
        return None
    state["repaired"] = today
    codex.save_state(settings, state)
    try:
        current = _installed(codex.find_codex(settings))
    except (LLMError, OSError, subprocess.SubprocessError):
        current = "0.0.0"
    latest = _latest(now, settled=timedelta(0), skip=state.get("rejected", []))
    if latest is None or _key(latest) <= _key(current):
        return {"version": current, "updated": False}
    return _change(db, settings, state, current, latest, now)


def _change(
    db: Database,
    settings: Settings,
    state: dict[str, Any],
    current: str,
    latest: str,
    now: datetime,
) -> dict[str, Any]:
    """下載、測試並換上新版。waiting 代表目前無法測試，和新版好壞無關。"""
    keep = {"version": current, "updated": False}
    if not _enough_quota(settings):
        return keep | {"waiting": True}
    folder = settings.data_dir / "tools" / f"codex-{latest}"
    try:
        if not _ready(folder, latest):
            # 之前下載了卻一直沒能測試的版本先刪掉，才不會越積越多。
            _clean(settings, state)
            _install(latest, folder)
    except (LLMError, OSError, subprocess.SubprocessError) as exc:
        # 多半是網路問題，不是新版的問題，之後再試。
        shutil.rmtree(folder, ignore_errors=True)
        return keep | {"why": str(exc)[:200]}
    try:
        _verify(db, settings, folder)
    except Exception as exc:
        why = str(exc)[:200] or type(exc).__name__
        if getattr(exc, "code", None) in ("quota", "login"):
            # 新版明確讀到額度用完或沒有登入。保留檔案，下次不必重新下載。
            return keep | {"waiting": True, "why": why}
        # 其他任何錯誤都不採用，例如額度的欄位改名。記下版本並清掉，才不會重複下載。
        log.warning("Codex %s 沒有通過測試：%s", latest, exc)
        state["rejected"] = [*state.get("rejected", []), latest]
        codex.save_state(settings, state)
        shutil.rmtree(folder, ignore_errors=True)
        return keep | {"rejected": latest, "why": why}
    state |= {"folder": folder.name, "previous": state.get("folder"), "switched": _stamp(now)}
    codex.save_state(settings, state)
    _clean(settings, state)
    return {"version": latest, "updated": True, "from": current}


def _ready(folder: Path, version: str) -> bool:
    """上次已經下載好，只是還沒測試。"""
    exe = codex.executable(folder)
    try:
        return exe is not None and _installed(exe) == version
    except (LLMError, OSError, subprocess.SubprocessError):
        return False


def _stamp(now: datetime) -> str:
    return f"{now:%Y-%m-%dT%H:%M:%SZ}"


def undo_if_broken(
    db: Database, settings: Settings, *, now: datetime | None = None
) -> dict[str, Any] | None:
    """換上新版後一次都沒成功、卻有失敗時，換回舊版。額度用完或沒有登入不算。在流程開始時檢查。"""
    now = now or datetime.now(UTC)
    state = codex.load_state(settings)
    switched = state.get("switched")
    if not switched or now - datetime.fromisoformat(switched) > _TRIAL:
        return None
    rows = db.all(
        "SELECT ok, error FROM llm_calls WHERE provider = 'codex' AND created_at > ? "
        "AND purpose <> 'update_check'",
        (switched,),
    )
    broken = [r for r in rows if not r["ok"] and not _not_its_fault(r["error"] or "")]
    if any(r["ok"] for r in rows) or not broken:
        return None
    bad = state["folder"].removeprefix("codex-")
    state["rejected"] = [*state.get("rejected", []), bad]
    state |= {"folder": state.get("previous"), "previous": None, "switched": None}
    codex.save_state(settings, state)
    return {"version": _installed(codex.find_codex(settings)), "updated": False, "undone": bad}


def _enough_quota(settings: Settings) -> bool:
    try:
        windows = codex.CodexProvider(settings).quota()
    except QuotaExhausted:
        return False
    except Exception:
        # 讀不到不代表用完，可能正是舊版壞了。由新版自己測試。
        return True
    # 比停止線多留一點，測試途中才不會剛好用到停止線。
    return all(window.remaining > MIN_REMAINING + 0.02 for window in windows)


def _not_its_fault(message: str) -> bool:
    # 「無法確認額度」可能就是新版改了格式，要算失敗。
    return (
        "沒有登入" in message
        or "額度剩" in message
        or "額度已用完" in message
        or looks_like_quota(message)
    )


def _verify(db: Database, settings: Settings, folder: Path) -> None:
    """登入方式、額度、模型清單和一次小型呼叫都正常，才算通過。"""
    exe = codex.executable(folder)
    if exe is None:
        raise LLMError("安裝後找不到執行檔")
    provider = codex.CodexProvider(settings, exe)
    provider.quota()
    names = provider.models()
    if provider.model not in names:
        if not names:
            raise LLMError("讀不到模型清單")
        provider.model = names[0]
    prompt = "請計算 17 加 25，把結果放在 sum。"
    if complete_and_log(db, provider, prompt, _SCHEMA, purpose="update_check").data["sum"] != 42:
        raise LLMError("測試問題的回答不正確")


def _latest(
    now: datetime, *, settled: timedelta = _SETTLED, skip: Sequence[str] = ()
) -> str | None:
    """已公開一段時間的最新正式版，不含 skip 列出的。"""
    times = json.loads(_npm("view", PACKAGE, "time", "--json"))
    ready = [
        version
        for version, at in times.items()
        if _VERSION.fullmatch(version)
        and version not in skip
        and now - datetime.fromisoformat(at.replace("Z", "+00:00")) >= settled
    ]
    return max(ready, key=_key, default=None)


def _install(version: str, folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    _npm("install", "--prefix", str(folder), "--ignore-scripts", "--no-audit", "--no-fund",
         f"{PACKAGE}@{version}", timeout=900)  # fmt: skip


def _npm(*args: str, timeout: float = 60) -> str:
    # 直接用 node 執行 npm。經過 .cmd 時，中文路徑可能出錯。
    node = shutil.which("node")
    if not node:
        raise LLMError("找不到 Node.js，無法更新 Codex CLI")
    script = Path(node).parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
    command = [node, str(script)] if script.is_file() else [shutil.which("npm") or "npm"]
    done = subprocess.run(
        [*command, *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=clean_env(),
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if done.returncode:
        raise LLMError(f"npm 執行失敗：{done.stderr.strip()[-200:]}")
    return done.stdout


def _installed(exe: Path) -> str:
    done = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=clean_env(),
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    found = _VERSION.search(done.stdout)
    if not found:
        raise LLMError("讀不到 Codex CLI 的版本")
    return found.group()


def _clean(settings: Settings, state: dict[str, Any]) -> None:
    """只留目前與前一版。最初手動安裝的那一份永遠保留。"""
    keep = {state.get("folder"), state.get("previous")}
    for path in (settings.data_dir / "tools").glob("codex-*"):
        if path.is_dir() and path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))
