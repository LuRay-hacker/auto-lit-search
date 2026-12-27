"""M5 迭代：偏好學習、回測、研究提案與每週流程。"""

from __future__ import annotations

from typing import Any

from autolit.core import Database, LLMProvider, Settings


def run_weekly(settings: Settings) -> int:
    """執行一次每週流程，回傳推薦的 run_id。可中斷後續跑。"""
    raise NotImplementedError("迭代模組尚未完成")


def evaluate(db: Database, settings: Settings) -> dict[str, Any]:
    """用標記回測目前的排序，回傳指標、信賴區間與證據是否足夠。"""
    raise NotImplementedError("迭代模組尚未完成")


def propose_directions(db: Database, settings: Settings, llm: LLMProvider, n: int = 3) -> list[int]:
    """提出研究方向並寫入 proposals，狀態一律為 pending，回傳 proposal_id。"""
    raise NotImplementedError("迭代模組尚未完成")
