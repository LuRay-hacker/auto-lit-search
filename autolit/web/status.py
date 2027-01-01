"""系統狀態：把每日流程的紀錄整理成看得懂的說明。欄位約定在 PLAN.md「執行狀態」。"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

from autolit.core import Database
from autolit.core.day import day_of
from autolit.iterate import audit
from autolit.iterate.weekly import _MAX_FAILURES

STEPS = {
    "fetch": ("抓取論文", "可能漏掉新論文，下次會從上次成功的日期接著抓。"),
    "audit": ("審核期刊與論文", "部分新論文還沒審核，之後會自動接著審。"),
    "versions": ("排序版本比較", "這次沿用原本的排序版本。"),
    "recommend": ("產生推薦", "這次沒有產生新的推薦。"),
    # 2026-12-29 起不再複查，只有舊的紀錄還有這一步。
    "review": ("第二個模型複查（已取消）", ""),
    "enrich": ("更新發表狀態", "推薦論文的發表狀態、引用數或撤回標示可能不是最新。"),
    "expert": ("AI 專家判斷", "部分推薦還沒有 AI 專家的判斷，下次執行會補。"),
    "spot_check": ("抽查初篩", "這週還沒抽查初篩有沒有漏掉好論文，明天會再試。"),
    "follow_up": ("研究方向追蹤", "這次沒有檢查新研究是否和你採用或保留的方向重疊，下次會再檢查。"),
    "recheck": ("研究方向重新查核", "有新論文可能已解決你的研究方向，還沒完成重新查核。"),
    "proposals": ("研究提案", "這次沒有新的研究方向。"),
    "backlog": ("評估舊論文", "舊論文會晚一點看完，不影響每日推薦。"),
    "coverage": ("漏抓檢查", "這次沒有檢查關鍵字漏掉的論文，不影響每日推薦，明天會再試。"),
    "backup": ("備份", "這次沒有完成備份。"),
    "tools": ("檢查 ChatGPT 命令列工具的新版", "繼續使用原本的版本。"),
    "notify": ("Windows 通知", "這次的結果沒有跳出通知。"),
}
# 只完成一部分時，影響和整個失敗不同的步驟。
PARTIAL = {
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
        "AI 額度已用到停止線，系統先停下來。",
        "不用處理，額度恢復後會照常執行。",
    ),
    "quota_unknown": (
        "讀不到剩餘的 AI 額度，為了避免產生費用而停止。",
        "通常會自己恢復。連續兩天都這樣時，多半是登入過期，請照使用說明重新登入。",
    ),
    "login": (
        "ChatGPT 的命令列工具沒有登入，或登入已過期。",
        "請照使用說明（docs/使用說明.md）的「重新登入」操作，之後會自動接著做。",
    ),
    "network": ("連不上資料來源或服務。", "請確認網路正常。網路沒問題的話不用處理，下次會再試。"),
    "model": (
        "AI 模型沒有回應，或回答不符合要求。",
        "先不用處理。連續幾天都這樣時，請執行 uv run autolit doctor 檢查登入與額度。",
    ),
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
    "paused": ("已依你的要求暫停使用這個模型。", "恢復後會自動接著做，不用處理。"),
    "internal": (
        "程式發生沒有預期到的錯誤。",
        "先等下一次自動重試。連續幾天都這樣時，把原始訊息貼給 ChatGPT 或 Claude 詢問。",
    ),
}
_LABELS = {"arxiv": "arXiv", "openalex": "OpenAlex", "jmlr": "JMLR", "eccv": "ECCV", "ecir": "ECIR"}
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


_PROVIDERS = {"codex": "ChatGPT", "antigravity": "Gemini", "ollama": "本機模型"}
_ROLES = {
    "primary": "主要分析",
    "screen": "摘要初篩",
    "expert": "AI 專家",
    "reviewer": "複查與 AI 專家",
}


def _models(models: list[dict[str, Any]]) -> dict[str, Any]:
    """目前使用的模型。改用備用模型或有新模型時，另外列出白話提示。"""
    hints, notes = [], []
    for m in models:
        name = _PROVIDERS.get(m["provider"], m["provider"])
        if m.get("paused"):
            hints.append(f"{name} 已暫停")
            notes.append(
                f"已依你的要求暫停使用 {name}。每日推薦照常產生，但新的全文細讀與研究方向追蹤會排隊，"
                "恢復後自動接著做。"
            )
            continue
        if m["fallback"]:
            hints.append("正在使用備用模型")
            if m["role"] == "expert":
                notes.append(
                    f"AI 專家原本使用的 {m['configured']} 目前不能用，可能是登入過期、"
                    f"Gemini 訂閱已結束或模型已停用。系統已自動改用免費的 {m['model']}。推薦照常產生，"
                    "只有「值不值得讀」的判斷可能稍有不同。不用處理，恢復後會自動換回來。"
                )
                continue
            notes.append(
                f"{name} 原本設定的 {m['configured']} 目前不能用，系統已自動改用 {m['model']}，"
                "評分標準可能和之前稍有不同。不用處理，原本的模型恢復後會自動換回來。"
            )
        if m["new_models"]:
            hints.append("有新模型可用")
            notes.append(
                f"{name} 有新模型可用：{'、'.join(m['new_models'])}。系統不會自動更換，"
                "以免評分標準改變。不想更換的話不用處理。"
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
        # 複查已取消，舊紀錄裡沒有成功也不算問題。
        if step["state"] in ("failed", "partial") and name != "review":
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
        "audit": audit.progress(db),
        **_models(status.get("models") or []),
        "backlog_why": CODES.get((status.get("backlog") or {}).get("code") or "", (None,))[0],
    }
