"""Windows 通知：每天最多一則，說明推薦結果，或還沒完成的原因。點開會開啟網頁。

使用 Windows 內建的通知，不裝額外軟體。第一次通知前會在目前使用者的登錄檔登記兩項：
通知顯示的名稱，以及 autolit: 連結（只會執行 serve --open，不接受任何參數）。
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from autolit.core import Database, Settings
from autolit.core.day import day_of
from autolit.iterate import expert, follow_up, status
from autolit.iterate.schedule import run_powershell

APP_ID = "autolit.papers"
LINK = "autolit"
# 還沒完成時先等自動重試，過了這段時間才通知。
_PATIENCE = timedelta(hours=3)
_REASONS = {
    "quota": "AI 額度用完了，恢復後會自動接著做",
    "quota_unknown": "讀不到 AI 額度，為避免產生費用而停止",
    "network": "連不上網路或資料來源",
    "model": "AI 模型沒有正常回應",
    "ollama": "Ollama 沒有開啟",
    "no_candidates": "沒有可以推薦的論文",
    "storage": "讀寫檔案失敗，請檢查磁碟空間",
}

_REGISTER = r"""
$app = "HKCU:\Software\Classes\AppUserModelId\$env:AUTOLIT_APP"
New-Item -Path $app -Force | Out-Null
Set-ItemProperty -Path $app -Name DisplayName -Value '論文推薦'
$link = "HKCU:\Software\Classes\$env:AUTOLIT_LINK"
New-Item -Path "$link\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path $link -Name '(default)' -Value 'URL:論文推薦'
Set-ItemProperty -Path $link -Name 'URL Protocol' -Value ''
Set-ItemProperty -Path "$link\shell\open\command" -Name '(default)' -Value $env:AUTOLIT_COMMAND
"""
_SHOW = """
$ErrorActionPreference = 'Stop'
[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
[void][Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime]
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($env:AUTOLIT_TOAST)
$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:AUTOLIT_APP)
$toast = New-Object Windows.UI.Notifications.ToastNotification $xml
$toast.Tag = 'daily'
$notifier.Show($toast)
[string]$notifier.Setting
"""
_REMOVE = r"""
foreach ($path in "AppUserModelId\$env:AUTOLIT_APP", $env:AUTOLIT_LINK) {
    $full = "HKCU:\Software\Classes\$path"
    if (Test-Path $full) { Remove-Item -Path $full -Recurse -Force -Confirm:$false }
}
"""


class NotificationsOff(RuntimeError):
    code = "notifications_off"


def after_run(db: Database, settings: Settings, mode: str, *, now: datetime | None = None) -> bool:
    """排程執行結束後呼叫。今天已通知過，或還會自動重試時不通知。回傳這次有沒有送出。"""
    now = now or datetime.now(UTC)
    today = str(day_of(now))
    row = db.one("SELECT * FROM runs WHERE kind = ? ORDER BY id DESC LIMIT 1", (mode,))
    if row is None or _notified(db, today):
        return False
    message = compose(db, row, now)
    if message is None:
        return False
    try:
        show(*message)
        result = {"result": today}
    except Exception as exc:
        result = {"error": str(exc)[:500], "code": status.reason_code(exc)}
    db.execute(
        "UPDATE runs SET stats = json_set(stats, '$.steps.notify', json(?)) WHERE id = ?",
        (json.dumps(result, ensure_ascii=False), row["id"]),
    )
    status.update(db, settings, row["id"])
    return "result" in result


def _notified(db: Database, today: str) -> bool:
    return bool(
        db.one(
            "SELECT 1 FROM runs WHERE json_extract(stats, '$.steps.notify.result') = ?", (today,)
        )
    )


def compose(db: Database, row: Any, now: datetime) -> tuple[str, str] | None:
    """通知的標題與內容。還會自動重試、不必打擾使用者時回傳 None。"""
    stats = json.loads(row["stats"])
    # 上一次通知本身的失敗，不是流程沒完成的原因。
    steps = {k: v for k, v in stats.get("steps", {}).items() if k != "notify"}
    if row["status"] == "done":
        return _finished(db, steps)
    # 避免循環匯入。
    from autolit.iterate.weekly import _MAX_FAILURES

    failures = stats.get("failures") or {}
    gave_up = failures.get("day") == str(day_of(now)) and failures["count"] >= _MAX_FAILURES
    if not gave_up and now - datetime.fromisoformat(row["started_at"]) < _PATIENCE:
        return None
    code = next((step["code"] for step in reversed(steps.values()) if "error" in step), None)
    reason = _REASONS.get(code or "", "程式發生錯誤")
    later = "今天不再自動重試，明天會再執行。" if gave_up else "之後會自動再試。"
    return "今天的論文推薦還沒完成", f"{reason}。{later}點這裡看詳情。"


def _finished(db: Database, steps: dict[str, Any]) -> tuple[str, str]:
    run_id = steps["recommend"]["result"]
    rows = db.all(
        "SELECT r.paper_id, f.worth_reading FROM recommendations r "
        "JOIN papers p ON p.id = r.paper_id AND p.backlog = 0 "
        "LEFT JOIN latest_feedback f ON f.paper_id = r.paper_id WHERE r.run_id = ?",
        (run_id,),
    )
    # 補選的一定是值得讀，分開寫才不會高估推薦的成效。
    rescued = expert.rescued(db)
    ranked = [row["worth_reading"] for row in rows if row["paper_id"] not in rescued]
    total, worth, added = len(rows), ranked.count(1), len(rows) - len(ranked)
    title = f"今天推薦 {total} 篇新論文" if total else "今天沒有達到推薦門檻的新論文"
    body = f"AI 專家認為其中 {worth} 篇值得讀。" if worth else ""
    if added:
        body = f"其中 {added} 篇是 AI 專家補選。"
        if worth:
            body += f"其他 {len(ranked)} 篇中，專家認為 {worth} 篇值得讀。"
    found = (steps.get("follow_up") or {}).get("result") or {}
    if close := sum(found.get(name, 0) for name in follow_up.ALERTS):
        body += f"有 {close} 篇論文和你保留的研究方向重疊。"
    failed = sum("error" in step for step in steps.values())
    if failed:
        body += f"另有 {failed} 個步驟沒有完成。"
    return title, body + "點這裡開啟網頁。"


def show(title: str, body: str) -> None:
    """送出一則通知，取代前一則。使用者關閉通知時丟出 NotificationsOff。"""
    python = Path(sys.executable).with_name("pythonw.exe")
    toast = (
        f'<toast activationType="protocol" launch="{LINK}:today"><visual>'
        f'<binding template="ToastGeneric"><text>{escape(title)}</text>'
        f"<text>{escape(body)}</text></binding></visual></toast>"
    )
    setting = run_powershell(
        _REGISTER + _SHOW,
        AUTOLIT_APP=APP_ID,
        AUTOLIT_LINK=LINK,
        AUTOLIT_COMMAND=f'"{python}" -X utf8 -m autolit.cli serve --open',
        AUTOLIT_TOAST=toast,
    ).strip()
    if setting and setting != "Enabled":
        raise NotificationsOff(f"Windows 的通知已關閉（{setting}），可在「設定 > 系統 > 通知」開啟")


def unregister() -> None:
    run_powershell(_REMOVE, AUTOLIT_APP=APP_ID, AUTOLIT_LINK=LINK)
