"""M2 篩選：本地初篩、摘要評估、深讀與選文。"""

from __future__ import annotations

from typing import Literal

from autolit.core import Database, LLMProvider, Settings


def recommend(
    db: Database,
    settings: Settings,
    llm: LLMProvider,
    *,
    depth: Literal["abstract", "deep"] = "abstract",
    limit: int = 10,
) -> int:
    """選出推薦論文，回傳 run_id。有未完成的同類流程時續跑，不重複呼叫模型。"""
    raise NotImplementedError("篩選模組尚未完成")


def calibration_sample(db: Database, settings: Settings, n: int = 50) -> list[int]:
    """抽出標記用論文並寫入 calibration_items。已抽過時回傳同一批。"""
    raise NotImplementedError("篩選模組尚未完成")
