"""執行官方 CLI 的共用工具。"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from autolit.core import LLMError

# 移除金鑰類環境變數，避免 CLI 改走付費 API，也避免把憑證交給模型工具。
_SECRET_ENV = re.compile(
    r"(API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET|PASSWORD|CREDENTIALS|VERTEX|^OPENAI_|^GOOGLE_CLOUD_)",
    re.I,
)
_QUOTA = re.compile(
    r"usage limit|rate limit|quota|too many requests|resource.?exhausted|\b429\b", re.I
)


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


def looks_like_quota(message: str) -> bool:
    return bool(_QUOTA.search(message))


def run(args: list[str], *, cwd: Path, timeout: float, stdin: str = "") -> tuple[int, str, str]:
    """執行程式並回傳結束代碼、標準輸出與錯誤輸出。逾時會結束整個程序樹。"""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        process = subprocess.Popen(
            args,
            cwd=cwd,
            env=clean_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
    except OSError as exc:
        raise LLMError(f"無法啟動 {Path(args[0]).name}：{exc}") from exc
    try:
        out, err = process.communicate(stdin, timeout=timeout)
    except BaseException as exc:
        kill_tree(process)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise LLMError(f"{Path(args[0]).name} 超過 {timeout:.0f} 秒沒有完成") from exc
        raise
    return process.returncode, out, err


def kill_tree(process: subprocess.Popen) -> None:
    # 只結束主程式時，Windows 上的子程序會繼續執行並消耗額度。
    if sys.platform == "win32" and process.poll() is None:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
            # 背景執行時沒有主控台，不加這個會跳出一閃就消失的視窗。
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    process.kill()
    process.wait()
