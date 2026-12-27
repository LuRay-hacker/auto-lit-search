"""M2 篩選：本地初篩、摘要評估、深讀與選文。"""

from __future__ import annotations

from typing import Literal

from autolit.core import Database, LLMProvider, Settings
from autolit.ranking import calibration, pipeline
from autolit.ranking.errors import RankingError
from autolit.ranking.params import Preference, RankerParams


def recommend(
    db: Database,
    settings: Settings,
    llm: LLMProvider,
    *,
    depth: Literal["abstract", "deep"] = "abstract",
    limit: int = 10,
) -> int:
    """選出推薦論文，回傳 run_id。有未完成的同類流程時續跑，不重複呼叫模型。"""
    if depth == "deep":
        raise NotImplementedError("全文深讀尚未完成")
    return pipeline.run_recommend(db, settings, llm, depth=depth, limit=limit)


def calibration_sample(db: Database, settings: Settings, n: int = 50) -> list[int]:
    """抽出標記用論文並寫入 calibration_items。已抽過時回傳同一批。"""
    return calibration.sample(db, settings, n)


__all__ = ["Preference", "RankerParams", "RankingError", "calibration_sample", "recommend"]
