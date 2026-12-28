"""系統狀態：把每日流程的紀錄整理成看得懂的說明。欄位約定在 PLAN.md「執行狀態」。"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

from autolit.core import Database
from autolit.core.day import day_of
from autolit.iterate.weekly import _MAX_FAILURES

STEPS = {
    "fetch": ("抓取論文", "可能漏掉新論文，下次會從上次成功的日期接著抓。"),
    "versions": ("排序版本比較", "這次沿用原本的排序版本。"),
    "recommend": ("產生推薦", "這次沒有產生新的推薦。"),
    "review": ("第二個模型複查", "這批推薦沒有經過複查，分數只來自第一個模型。"),
    "enrich": ("更新發表狀態", "推薦論文的發表狀態、引用數或撤回標示可能不是最新。"),
    "expert": ("AI 專家判斷", "部分推薦還沒有 AI 專家的判斷，下次執行會補。"),
    "follow_up": ("研究方向追蹤", "這次沒有檢查新研究是否和你採用或保留的方向重疊，下次會再檢查。"),
    "recheck": ("研究方向重新查核", "有新論文可能已解決你的研究方向，還沒完成重新查核。"),
    "proposals": ("研究提案", "這次沒有新的研究方向。"),
    "backlog": ("評估舊論文", "舊論文會晚一點看完，不影響每日推薦。"),
    "coverage": ("漏抓檢查", "這次沒有檢查關鍵字漏掉的論文，不影響每日推薦，明天會再試。"),
    "backup": ("備份", "這次沒有完成備份。"),
    "notify": ("Windows 通知", "這次的結果沒有跳出通知。"),
}
# 只完成一部分時，影響和整個失敗不同的步驟。
PARTIAL = {
    "review": "推薦的論文都已複查，但有幾篇達標的還沒輪到，今天的推薦可能較少。"
    "沒輪到的會留到隔天。",
    "coverage": "關鍵字漏掉的論文暫時不會補進，不影響每日推薦。",
}
STEP_STATES = {
    "ok": "完成",
    "partial": "部分完成",
    "failed": "失敗",
    "skipped": "這次不需要",
    "pending": "還沒做到",
}
SOURCE_STATES = {
    "ok": "成功",
    "failed": "失敗",
    "not_published": "名單尚未公開，或該年沒有舉辦",
    "not_due": "這次沒輪到（每週一次）",
}
# 每種問題的白話說明，以及使用者該做什麼。
CODES = {
    "ollama": (
        "Ollama 沒有開啟或缺少模型，無法比對論文內容。",
        "請開啟 Ollama，之後的檢查會接著做。",
    ),
    "quota": (
        "AI 額度快用完，系統先停下來，保留給你自己使用。",
        "不用處理，額度恢復後會照常執行。",
    ),
    "quota_unknown": (
        "讀不到剩餘的 AI 額度，為了避免產生費用而停止。",
        "請確認 ChatGPT 與 Gemini 的命令列工具仍在登入狀態。",
    ),
    "network": ("連不上資料來源或服務。", "請確認網路正常。網路沒問題的話不用處理，下次會再試。"),
    "model": ("AI 模型沒有回應，或回答不符合要求。", "先不用處理。連續幾天都這樣時再檢查。"),
    "few_examples": (
        "已評估的切題論文還太少，暫時沒有檢查。",
        "不用處理，評估的論文夠多後會自動開始。",
    ),
    "no_candidates": ("沒有可以推薦的論文。", "不用處理。"),
    "storage": ("讀寫檔案失敗。", "請確認磁碟還有空間，而且資料夾沒有被其他程式占用。"),
    "notifications_off": (
        "Windows 的通知已關閉。",
        "想收到通知時，請到 Windows「設定 > 系統 > 通知」開啟「論文推薦」。",
    ),
    "not_configured": ("這項功能還沒設定。", "不需要這項功能時不用處理。"),
    "internal": ("程式發生沒有預期到的錯誤。", "請把原始訊息貼給 Claude 處理。"),
}
_LABELS = {"arxiv": "arXiv", "openalex": "OpenAlex", "jmlr": "JMLR", "eccv": "ECCV"}
_FLOWS = "kind IN ('daily', 'weekly')"


def _explain(code: str | None, message: str | None) -> dict[str, Any]:
    why, todo = CODES.get(code or "", CODES["internal"])
    return {"why": why, "todo": todo, "raw": message}


def _source_label(name: str) -> str:
    if name in _LABELS:
        return _LABELS[name]
    conference = name.split(":", 1)[-1].replace("-", " ")
    head = conference.rstrip("0123456789 ")
    return f"{head.upper()} {conference[len(head) :].strip()}".strip()


_PROVIDERS = {"codex": "ChatGPT", "antigravity": "Gemini"}
_ROLES = {"primary": "主要分析", "reviewer": "複查與 AI 專家"}


def _models(models: list[dict[str, Any]]) -> dict[str, Any]:
    """目前使用的模型。改用備用模型或有新模型時，另外列出白話提示。"""
    hints, notes = [], []
    for m in models:
        name = _PROVIDERS.get(m["provider"], m["provider"])
        if m["fallback"]:
            hints.append("正在使用備用模型")
            notes.append(
                f"{name} 原本設定的 {m['configured']} 目前不能用，系統已自動改用 {m['model']}，"
                "評分標準可能和之前稍有不同。不用處理，原本的模型恢復後會自動換回來。"
            )
        if m["new_models"]:
            hints.append("有新模型可用")
            notes.append(
                f"{name} 有新模型可用：{'、'.join(m['new_models'])}。系統不會自動更換，"
                "以免評分標準改變。想換的話，請告訴 Claude 先比較再更換。"
            )
    return {
        "models": [{"role": _ROLES.get(m["role"], m["role"]), "model": m["model"]} for m in models],
        "model_hints": list(dict.fromkeys(hints)),
        "model_notes": notes,
    }


def _read(row: Any) -> dict[str, Any]:
    """舊紀錄沒有 status 欄位，回傳空白內容。"""
    status = json.loads(row["stats"]).get("status") if row else None
    return status if isinstance(status, dict) else {}


def arxiv_states(db: Database) -> dict[date, set[str]]:
    """近期每一天各次流程的 arXiv 抓取結果。沒有紀錄的以 unknown 表示。"""
    states: dict[date, set[str]] = {}
    for row in db.all(
        f"SELECT stats, started_at FROM runs WHERE {_FLOWS} ORDER BY id DESC LIMIT 60"
    ):
        source = (_read(row).get("sources") or {}).get("arxiv") or {}
        day = day_of(datetime.fromisoformat(row["started_at"]))
        states.setdefault(day, set()).add(source.get("state") or "unknown")
    return states


def overview(db: Database, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    row = db.one(f"SELECT * FROM runs WHERE {_FLOWS} ORDER BY id DESC LIMIT 1")
    success = db.one(
        f"SELECT max(coalesce(finished_at, started_at)) FROM runs WHERE {_FLOWS} AND status = 'done'"
    )[0]
    status = _read(row)
    steps = status.get("steps") or {}
    problems = []
    for name, step in steps.items():
        if step["state"] in ("failed", "partial"):
            label, effect = STEPS.get(name, (name, ""))
            if step["state"] == "partial":
                effect = PARTIAL.get(name, effect)
            ending = "只完成一部分" if step["state"] == "partial" else "沒有成功"
            if step.get("code") == "few_examples":
                ending = "還沒開始"
            problems.append(
                {
                    "step": name,
                    "title": f"{label}{ending}",
                    "effect": effect,
                    **_explain(step.get("code"), step.get("message")),
                }
            )
    sources = [
        {
            "label": _source_label(name),
            "state": SOURCE_STATES.get(source["state"], source["state"]),
            "failed": source["state"] == "failed",
            "last_success": source.get("last_success"),
            "raw": source.get("message") if source["state"] == "failed" else None,
        }
        for name, source in (status.get("sources") or {}).items()
    ]
    broken = [source for source in sources if source["failed"]]
    # 抓取步驟可能仍算完成。只要有來源失敗，就直接說是哪些來源。
    if broken:
        problems = [p for p in problems if p["step"] != "fetch"]
        names = "、".join(source["label"] for source in broken[:3])
        if len(broken) > 3:
            names += f" 等 {len(broken)} 個來源"
        # 整個步驟失敗時，每個來源的訊息都相同，只列一次。
        raw = "；".join(dict.fromkeys(s["raw"] for s in broken if s["raw"])) or None
        code = next(s.get("code") for s in status["sources"].values() if s["state"] == "failed")
        problems.insert(
            0,
            {
                "step": "fetch",
                "title": f"{names} 沒有抓取成功",
                "effect": STEPS["fetch"][1],
                **_explain(code, raw),
            },
        )
    failed = row is not None and row["status"] == "failed"
    if failed and not any(s["state"] == "failed" for s in steps.values()):
        # 舊紀錄或還沒進入任何步驟就失敗，只有整體的錯誤訊息。
        problems.append({"title": "流程沒有完成", "effect": "", **_explain(None, row["error"])})
    latest = db.one("SELECT * FROM runs ORDER BY id DESC LIMIT 1")
    if latest and latest["kind"] == "recommend" and latest["status"] == "failed" and not failed:
        # 使用者自己執行的推薦，不屬於每日流程。
        problems.append(
            {"title": "最近一次推薦沒有完成", "effect": "", **_explain(None, latest["error"])}
        )
    failures = (json.loads(row["stats"]).get("failures") or {}) if row else {}
    return {
        "recorded": bool(status),
        "state": latest["status"] if latest else None,
        "last_success": success,
        "problems": problems,
        # 上方已說明複查失敗的那一天，清單裡不必再說一次。
        "review_day": day_of(datetime.fromisoformat(row["started_at"]))
        if (steps.get("review") or {}).get("state") == "failed"
        else None,
        "gave_up": failed
        and failures.get("day") == str(day_of(now))
        and failures.get("count", 0) >= _MAX_FAILURES,
        "max_failures": _MAX_FAILURES,
        "steps": [
            {
                "label": STEPS.get(name, (name,))[0],
                "state": STEP_STATES.get(step["state"], step["state"]),
            }
            for name, step in steps.items()
        ],
        "sources": sources,
        "quota": status.get("quota") or [],
        "backlog": status.get("backlog"),
        "coverage": status.get("coverage"),
        **_models(status.get("models") or []),
        "backlog_why": CODES.get((status.get("backlog") or {}).get("code") or "", (None,))[0],
    }
