"""Codex CLI 自動更新：新版先裝在另外的資料夾，通過測試才換上，換上後不能用就換回舊版。

只在流程的最後、沒有呼叫模型時執行。正在使用的版本不會被覆蓋。
Antigravity CLI 由 Google 自動更新，不在這裡處理。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from autolit.core import Database, LLMError, Settings, complete_and_log
from autolit.llm import codex
from autolit.llm.process import clean_env, looks_like_quota
from autolit.llm.quota import MIN_REMAINING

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
    state["checked"] = f"{now:%Y-%m-%dT%H:%M:%SZ}"
    codex.save_state(settings, state)
    current = _installed(codex.find_codex(settings))
    latest = _latest(now)
    if latest is None or _key(latest) <= _key(current) or latest in state.get("rejected", []):
        return {"version": current, "updated": False}
    if not _enough_quota(settings):
        # 額度不足時沒辦法測試，先不下載，明天再試。
        state.pop("checked")
        codex.save_state(settings, state)
        return {"version": current, "updated": False}
    folder = settings.data_dir / "tools" / f"codex-{latest}"
    try:
        _install(latest, folder)
    except (LLMError, OSError, subprocess.SubprocessError) as exc:
        # 多半是網路問題，不是新版的問題，下週再試。
        shutil.rmtree(folder, ignore_errors=True)
        return {"version": current, "updated": False, "why": str(exc)[:200]}
    try:
        _verify(db, settings, folder)
    except Exception as exc:
        # 任何錯誤都不採用，例如額度的欄位改名。記下版本並清掉，才不會每週重複下載。
        logging.getLogger("autolit.llm").warning("Codex %s 沒有通過測試：%s", latest, exc)
        state["rejected"] = [*state.get("rejected", []), latest]
        codex.save_state(settings, state)
        shutil.rmtree(folder, ignore_errors=True)
        why = str(exc)[:200] or type(exc).__name__
        return {"version": current, "updated": False, "rejected": latest, "why": why}
    old = state.get("folder")
    state |= {"folder": folder.name, "previous": old, "switched": state["checked"]}
    codex.save_state(settings, state)
    _clean(settings, state)
    return {"version": latest, "updated": True, "from": current}


def undo_if_broken(
    db: Database, settings: Settings, *, now: datetime | None = None
) -> dict[str, Any] | None:
    """換上新版後一次都沒成功、卻有失敗時，換回舊版。額度用完不算。在流程開始時檢查。"""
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
    broken = [r for r in rows if not r["ok"] and not _drained(r["error"] or "")]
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
    except LLMError:
        return False
    # 比停止線多留一點，測試途中才不會剛好用到停止線。
    return all(window.remaining > MIN_REMAINING + 0.02 for window in windows)


def _drained(message: str) -> bool:
    # 「無法確認額度」可能就是新版改了格式，要算失敗。
    return "額度剩" in message or "額度已用完" in message or looks_like_quota(message)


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


def _latest(now: datetime) -> str | None:
    """已公開一段時間的最新正式版。"""
    times = json.loads(_npm("view", PACKAGE, "time", "--json"))
    ready = [
        version
        for version, at in times.items()
        if _VERSION.fullmatch(version)
        and now - datetime.fromisoformat(at.replace("Z", "+00:00")) >= _SETTLED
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
