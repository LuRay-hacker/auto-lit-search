"""Windows 工作排程。登入後與每 15 分鐘各檢查一次，到期才真正執行，所以開機或喚醒後很快就會開始。

已完成或還沒到期就立刻結束；因額度或連線中斷的，之後的檢查會接著做完。
不需要系統管理員權限，也不會跳出視窗。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from autolit.core.settings import ROOT

TASK = "autolit"

# 參數由環境變數傳入，不拼進指令，路徑含中文或引號也不會出錯。
_CREATE = r"""
$ErrorActionPreference = 'Stop'
$action = New-ScheduledTaskAction -Execute $env:AUTOLIT_PYTHON `
    -Argument "-X utf8 -m autolit.cli $env:AUTOLIT_MODE --if-due" -WorkingDirectory $env:AUTOLIT_ROOT
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).Date `
    -RepetitionInterval (New-TimeSpan -Minutes 15)
$logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$logon.Delay = 'PT1M'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4)
Register-ScheduledTask -TaskName $env:AUTOLIT_TASK -Action $action -Trigger $repeat, $logon `
    -Settings $settings -Force | Out-Null
"""
_REMOVE = """
$ErrorActionPreference = 'Stop'
if (Get-ScheduledTask -TaskName $env:AUTOLIT_TASK -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $env:AUTOLIT_TASK -Confirm:$false
}
"""
_STATUS = """
$ErrorActionPreference = 'Stop'
$task = Get-ScheduledTask -TaskName $env:AUTOLIT_TASK -ErrorAction SilentlyContinue
if ($task) {
    $info = $task | Get-ScheduledTaskInfo
    @{ state = [string]$task.State; next = [string]$info.NextRunTime
        repeat = [string]$task.Triggers[0].Repetition.Interval; triggers = @($task.Triggers).Count
        folder = $task.Actions[0].WorkingDirectory
        mode = if ($task.Actions[0].Arguments -match ' daily ') { 'daily' } else { 'weekly' } } | ConvertTo-Json -Compress
}
"""


def enable(mode: str) -> None:
    """開啟或改設排程。同時只有一個，切換模式會取代舊的。"""
    python = Path(sys.executable).with_name("pythonw.exe")  # 執行時不跳出黑色視窗
    if not python.exists():
        python = Path(sys.executable)
    run_powershell(_CREATE, AUTOLIT_PYTHON=str(python), AUTOLIT_MODE=mode)


def disable() -> None:
    run_powershell(_REMOVE)


def status() -> dict[str, Any] | None:
    """沒有設定排程時回傳 None。"""
    output = run_powershell(_STATUS).strip()
    return json.loads(output) if output else None


def run_powershell(script: str, **values: str) -> str:
    if sys.platform != "win32":
        raise RuntimeError("排程與通知只支援 Windows")
    prefix = "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
    done = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            prefix + script + "\nexit 0",
        ],
        env={**os.environ, "AUTOLIT_TASK": TASK, "AUTOLIT_ROOT": str(ROOT), **values},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if done.returncode != 0:
        raise RuntimeError(f"Windows 指令執行失敗：{done.stderr.strip()[:300]}")
    return done.stdout
