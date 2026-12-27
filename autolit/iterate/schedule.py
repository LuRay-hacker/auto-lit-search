"""Windows 工作排程。每天啟動一次，每週模式滿一週才真正執行；關機錯過時，開機後補跑一次。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from autolit.core.settings import ROOT

TASK = "autolit"

# 參數由環境變數傳入，不拼進指令，路徑含中文或引號也不會出錯。
_CREATE = """
$ErrorActionPreference = 'Stop'
$action = New-ScheduledTaskAction -Execute $env:AUTOLIT_PYTHON `
    -Argument "-X utf8 -m autolit.cli $env:AUTOLIT_MODE --if-due" -WorkingDirectory $env:AUTOLIT_ROOT
$trigger = New-ScheduledTaskTrigger -Daily -At $env:AUTOLIT_TIME
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $env:AUTOLIT_TASK -Action $action -Trigger $trigger `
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
        folder = $task.Actions[0].WorkingDirectory
        mode = if ($task.Actions[0].Arguments -match ' daily ') { 'daily' } else { 'weekly' } } | ConvertTo-Json -Compress
}
"""


def enable(time: str, mode: str) -> None:
    """開啟或改設排程。同時只有一個，切換模式會取代舊的。"""
    python = Path(sys.executable).with_name("pythonw.exe")  # 執行時不跳出黑色視窗
    if not python.exists():
        python = Path(sys.executable)
    _powershell(_CREATE, AUTOLIT_PYTHON=str(python), AUTOLIT_TIME=time, AUTOLIT_MODE=mode)


def disable() -> None:
    _powershell(_REMOVE)


def status() -> dict[str, str] | None:
    """沒有設定排程時回傳 None。"""
    output = _powershell(_STATUS).strip()
    return json.loads(output) if output else None


def _powershell(script: str, **values: str) -> str:
    if sys.platform != "win32":
        raise RuntimeError("排程功能只支援 Windows")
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
    )
    if done.returncode != 0:
        raise RuntimeError(f"設定排程失敗：{done.stderr.strip()[:300]}")
    return done.stdout
