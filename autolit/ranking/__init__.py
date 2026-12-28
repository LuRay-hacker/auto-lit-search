"""M2 篩選：本地初篩、摘要評估、深讀與選文。"""

from __future__ import annotations

from typing import Literal

import numpy as np

from autolit.core import Database, LLMError, LLMProvider, Preference, Settings
from autolit.llm import get_llm
from autolit.ranking import calibration, pipeline
from autolit.ranking.embedding import paper_vectors
from autolit.ranking.errors import RankingError
from autolit.ranking.prefilter import baseline_scores


def recommend(
    db: Database,
    settings: Settings,
    llm: LLMProvider,
    *,
    depth: Literal["abstract", "deep"] = "abstract",
    limit: int = 10,
    daily: bool = False,
    taste: Preference | None = None,
) -> int:
    """選出推薦論文，回傳 run_id。有未完成的同類流程時續跑，不重複呼叫模型。

    daily 使用每日模式的上限。沒有夠好的論文時，可能少推薦或不推薦。
    taste 是從判斷學到的偏好，只影響每日模式先評估哪些頂會存量。
    """
    reviewer = None
    if depth == "deep" and settings.llm.reviewer:
        try:
            reviewer = get_llm(settings, "reviewer")
        except LLMError:
            reviewer = None  # 沒有安裝複查工具時，仍以主分析完成推薦
    return pipeline.run_recommend(
        db,
        settings,
        llm,
        depth=depth,
        limit=limit,
        reviewer=reviewer,
        daily=daily,
        taste=taste,
    )


def calibration_sample(db: Database, settings: Settings, n: int = 50) -> list[int]:
    """抽出標記用論文並寫入 calibration_items。已抽過時回傳同一批。"""
    return calibration.sample(db, settings, n)


def embed_papers(db: Database, settings: Settings, paper_ids: list[int]) -> dict[int, np.ndarray]:
    """取得已正規化的論文向量，缺少的才計算。"""
    return paper_vectors(db, settings, paper_ids)


__all__ = ["RankingError", "baseline_scores", "calibration_sample", "embed_papers", "recommend"]
