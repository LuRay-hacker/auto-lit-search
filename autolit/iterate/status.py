"""執行狀態：把每一步的結果整理成網頁與通知可以直接顯示的格式。

格式約定寫在 PLAN.md「執行狀態」。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from typing import Any

from autolit.core import Database, LLMError, Settings
from autolit.iterate import coverage
from autolit.sources import cloud

VERSION = 1
# 依執行順序。
STEPS = (
    "fetch",
    "versions",
    "recommend",
    "review",
    "enrich",
    "expert",
    "follow_up",
    "recheck",
    "proposals",
    "backlog",
    "coverage",
    "backup",
    "notify",
)
# 名單尚未公開時，這兩種來源的檔案還不存在。
_EDITIONS = ("acl:", "paperlists:")
_MISSING = "沒有這份資料"


def reason_code(exc: BaseException) -> str:
    """錯誤對應的原因代碼。各模組的錯誤類別用 code 標明。"""
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        return code
    if isinstance(exc, ConnectionError | TimeoutError):
        return "network"
    return "storage" if isinstance(exc, OSError | sqlite3.Error) else "internal"


def update(db: Database, settings: Settings, run_id: int, *, final: bool = False) -> None:
    """重新整理並寫入這次執行的狀態。final 時才讀剩餘額度，因為要啟動外部程式。"""
    row = db.one("SELECT status, stats FROM runs WHERE id = ?", (run_id,))
    stats = json.loads(row["stats"])
    steps = stats.get("steps", {})
    old = stats.get("status") or {}
    listed = _recommend_stats(db, steps, run_id)
    status = {
        "version": VERSION,
        "updated_at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "sources": _sources(settings, steps.get("fetch"), _unpublished_before(db, run_id)),
        "steps": _steps(settings, steps, listed, finished=row["status"] == "done"),
        "quota": _quota(settings) if final else old.get("quota", []),
        "backlog": _backlog(db, settings, steps.get("backlog") or {}),
        "coverage": _coverage(db, settings, steps, old.get("coverage"), run_id, final=final),
        "models": _models(settings) if final else old.get("models", []),
    }
    db.execute(
        "UPDATE runs SET stats = json_set(stats, '$.status', json(?)) WHERE id = ?",
        (json.dumps(status, ensure_ascii=False), run_id),
    )


def _coverage(
    db: Database,
    settings: Settings,
    steps: dict[str, Any],
    old: dict[str, Any] | None,
    run_id: int,
    *,
    final: bool,
) -> dict[str, Any] | None:
    """漏抓檢查的累計結果。論文越多算得越久，只在檢查完成與流程結束時重算。"""
    result = (steps.get("coverage") or {}).get("result") or {}
    if final or result.get("until") and result["until"] != (old or {}).get("until"):
        return coverage.progress(db, settings)
    if old:
        return old
    row = db.one(
        "SELECT json_extract(stats, '$.status.coverage') AS found FROM runs "
        "WHERE kind IN ('daily', 'weekly') AND id < ? ORDER BY id DESC LIMIT 1",
        (run_id,),
    )
    return json.loads(row["found"]) if row and row["found"] else None


def _recommend_stats(db: Database, steps: dict[str, Any], run_id: int) -> dict[str, Any]:
    """這次流程產生的推薦紀錄。推薦失敗時也讀得到已完成的部分。"""
    listed = (steps.get("recommend") or {}).get("result")
    row = db.one(
        "SELECT stats FROM runs WHERE id = ?"
        if listed
        else "SELECT stats FROM runs WHERE kind = 'recommend' AND id > ? ORDER BY id DESC LIMIT 1",
        (listed or run_id,),
    )
    return json.loads(row["stats"]) if row else {}


def _entry(state: str, code: str | None = None, message: str | None = None) -> dict[str, Any]:
    return {"state": state, "code": code, "message": message}


def _steps(
    settings: Settings, steps: dict[str, Any], listed: dict[str, Any], *, finished: bool
) -> dict[str, Any]:
    out = {}
    for name in STEPS:
        step = steps.get(name)
        if name == "review":
            out[name] = _review(settings, steps, listed)
        elif step is None and name in ("backup", "notify") and finished:
            out[name] = _entry("pending")
        elif step is None:
            out[name] = _absent(settings, name, finished)
        elif "error" in step:
            out[name] = _entry("failed", step.get("code", "internal"), step["error"])
        else:
            out[name] = _partial(settings, name, step["result"]) or _entry("ok")
    return out


def _absent(settings: Settings, name: str, finished: bool) -> dict[str, Any]:
    if name == "expert" and not settings.llm.reviewer:
        return _entry("skipped", "not_configured", "沒有設定複查模型")
    if finished:
        return _entry("skipped", "not_due", "這次不需要執行")
    return _entry("pending")


def _review(settings: Settings, steps: dict[str, Any], listed: dict[str, Any]) -> dict[str, Any]:
    if not settings.llm.reviewer:
        return _entry("skipped", "not_configured", "沒有設定複查模型")
    if error := listed.get("review_error"):
        return _entry("failed", listed.get("review_code", "model"), error)
    if "result" not in steps.get("recommend", {}):
        return _entry("pending")
    if "reviewed" not in listed:
        return _entry("failed", "not_configured", "無法啟動複查工具，這次沒有複查")
    if error := listed.get("review_more_error"):
        waiting = listed.get("review_waiting", 0)
        message = f"還有 {waiting} 篇達標的論文沒複查，留到隔天：{error}"
        return _entry("partial", listed.get("review_more_code", "model"), message)
    return _entry("ok")


def _partial(settings: Settings, name: str, result: Any) -> dict[str, Any] | None:
    """步驟沒有失敗，但只完成一部分。"""
    if not isinstance(result, dict):
        return None
    if name == "fetch":
        last_success = _last_success(settings)
        problems = [
            job
            for job, message in _attempts(result).items()
            if message and not _unpublished(job, message, last_success(job))
        ]
        if problems:
            names = "、".join(problems)
            return _entry("partial", "network", f"{len(problems)} 個來源沒有完成：{names}")
    if name == "coverage" and not result.get("until"):
        return _entry("partial", result.get("code"), result.get("note"))
    if name == "enrich" and result.get("withdrawn_error"):
        message = f"沒有核對推薦過的論文是否撤回：{result['withdrawn_error']}"
        return _entry("partial", "network", message)
    if name == "expert" and result.get("judged", 0) < result.get("asked", 0):
        message = f"只判斷了 {result['judged']}/{result['asked']} 篇"
        if result.get("error"):
            message += f"：{result['error']}"
        return _entry("partial", result.get("code") or "model", message)
    return None


def _attempts(result: dict[str, Any]) -> dict[str, str | None]:
    """這次抓過的來源與錯誤訊息，成功時為 None。雲端失敗但電腦補抓成功，算成功。"""
    online, direct = result.get("cloud") or {}, result.get("direct") or {}
    out: dict[str, str | None] = dict.fromkeys(cloud.SOURCES)
    out |= online.get("errors", {})
    out |= dict.fromkeys(direct.get("by_source", {}))
    out |= direct.get("errors", {})
    return out


def _unpublished(job: str, message: str, last: date | None) -> bool:
    return job.startswith(_EDITIONS) and _MISSING in message and last is None


def incomplete(settings: Settings, errors: dict[str, str]) -> bool:
    """有沒有需要隔天重抓的來源。名單尚未公開的不算，下週再看就好。"""
    state = _last_success(settings)
    return any(not _unpublished(job, text, state(job)) for job, text in errors.items())


def _last_success(settings: Settings) -> Any:
    from autolit import sources

    return sources._State(settings).last_success


def _unpublished_before(db: Database, run_id: int) -> set[str]:
    """上一次流程中，標示為尚未公開的名單。"""
    row = db.one(
        "SELECT json_extract(stats, '$.status.sources') AS sources FROM runs "
        "WHERE kind IN ('daily', 'weekly') AND id < ? "
        "AND json_extract(stats, '$.status.sources') NOT IN ('{}') ORDER BY id DESC LIMIT 1",
        (run_id,),
    )
    found = json.loads(row["sources"]) if row else {}
    return {job for job, entry in found.items() if entry["state"] == "not_published"}


def _sources(
    settings: Settings, step: dict[str, Any] | None, unpublished: set[str]
) -> dict[str, Any]:
    if step is None:
        return {}
    last_success = _last_success(settings)
    attempts = _attempts(step["result"]) if "result" in step else {}
    out = {}
    for job in _jobs(settings):
        last = last_success(job)
        if "error" in step:
            entry = _entry("failed", step.get("code", "internal"), step["error"])
        elif job not in attempts and job in unpublished and last is None:
            # 名單每週才查一次，其他日子沿用上次的結果。
            entry = _entry("not_published", "not_published", "名單尚未公開，或該年沒有舉辦")
        elif job not in attempts:
            entry = _entry("not_due", "not_due", "這次沒輪到，每週抓一次")
        elif (message := attempts[job]) is None:
            entry = _entry("ok")
        elif _unpublished(job, message, last):
            entry = _entry("not_published", "not_published", "名單尚未公開，或該年沒有舉辦")
        else:
            entry = _entry("failed", "network", message)
        out[job] = {**entry, "last_success": last.isoformat() if last else None}
    return out


def _jobs(settings: Settings) -> list[str]:
    from autolit import sources
    from autolit.sources.base import Context

    # 只列出名稱，不會連線。
    context = Context(settings, None, lambda job: date.today(), date.today())
    return [name for source in sources.SOURCES.values() for name in source(context)]


def _quota(settings: Settings) -> list[dict[str, Any]]:
    from autolit import llm

    out = []
    for role in ("primary", "reviewer"):
        if not getattr(settings.llm, role):
            continue
        try:
            provider = llm.get_llm(settings, role)
            windows = provider.quota() if hasattr(provider, "quota") else []
        except LLMError:
            continue
        out += [
            {
                "provider": provider.name,
                "window": window.name,
                "remaining": round(window.remaining, 4),
                "resets_at": window.resets_at.isoformat() if window.resets_at else None,
            }
            for window in windows
        ]
    return out


def _models(settings: Settings) -> list[dict[str, Any]]:
    """各角色目前使用的模型、是不是備用的，以及有沒有還沒看過的新模型。"""
    from autolit import llm

    out = []
    for role in ("primary", "reviewer"):
        if getattr(settings.llm, role):
            try:
                out.append({"role": role} | llm.model_status(settings, llm.get_llm(settings, role)))
            except LLMError:
                continue
    return out


def _backlog(db: Database, settings: Settings, step: dict[str, Any]) -> dict[str, Any]:
    from autolit.ranking import backlog

    code = step.get("code") or (step.get("result") or {}).get("code")
    limit = (step.get("result") or {}).get("limit")
    return backlog.progress(db, settings, settings.llm.primary, limit) | {"code": code}
