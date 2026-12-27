"""最後排序的計分與新舊版本交錯。篩選與迭代共用，確保回測和正式推薦用同一套算法。"""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from autolit.core.db import Database


class Preference(BaseModel):
    """邏輯迴歸係數。存在排序版本裡，還原舊版時偏好也會一起還原。"""

    model_config = ConfigDict(extra="forbid")

    embedding_model: str
    coef: list[float]
    intercept: float = 0.0
    # 訓練用的標記來自誰，例如 {"expert": 50}。介面據此說明，不把專家標記當成個人偏好。
    raters: dict[str, int] = Field(default_factory=dict)

    def scores(self, vectors: dict[int, np.ndarray]) -> dict[int, float]:
        """分數越高越符合偏好。呼叫前要確認向量模型相同。"""
        coef = np.asarray(self.coef, dtype=np.float32)
        return {pid: float(vector @ coef) + self.intercept for pid, vector in vectors.items()}


class RankerParams(BaseModel):
    """ranker_versions.params 的內容。各權重只看相對大小。"""

    model_config = ConfigDict(extra="forbid")

    # 本地初篩
    bm25_weight: float = Field(default=1.0, ge=0)
    vector_weight: float = Field(default=1.0, ge=0)
    preference_weight: float = Field(default=1.0, ge=0)
    extra_terms: list[str] = Field(default_factory=list)
    # 最後排序
    novelty_weight: float = Field(default=1.0, ge=0)
    extension_weight: float = Field(default=1.0, ge=0)
    final_preference_weight: float = Field(default=0.0, ge=0)
    # 沒有偏好模型時，兩個偏好權重都不生效
    preference: Preference | None = None


class RankerVersion(BaseModel):
    id: int
    params: RankerParams


def ranker_version(db: Database, status: str) -> RankerVersion | None:
    """讀取 active 或 candidate 版本。"""
    row = db.one(
        "SELECT id, params FROM ranker_versions WHERE status = ? ORDER BY id DESC LIMIT 1",
        (status,),
    )
    if not row:
        return None
    return RankerVersion(id=row["id"], params=RankerParams(**json.loads(row["params"])))


def percentiles(values: dict[int, float]) -> dict[int, float]:
    """換算成 0 到 1 的名次，1 最好。同分者取平均名次。"""
    if len(values) < 2:
        return dict.fromkeys(values, 0.5)
    ordered = sorted(values.values())
    first: dict[float, int] = {}
    last: dict[float, int] = {}
    for index, value in enumerate(ordered):
        first.setdefault(value, index)
        last[value] = index
    top = len(ordered) - 1
    return {key: (first[v] + last[v]) / 2 / top for key, v in values.items()}


def final_scores(
    evaluations: dict[int, dict[str, Any]],
    params: RankerParams,
    preference: dict[int, float] | None = None,
) -> dict[int, float]:
    """合併新穎、延伸空間與個人偏好，分數介於 0 與 1。

    evaluations 是 paper_id 對應到 evaluations.result，需含 novelty 與 extension。
    preference 由 Preference.scores 產生；沒有偏好分數的論文以中間名次計算。
    """
    parts = [
        (params.novelty_weight, percentiles({k: v["novelty"] for k, v in evaluations.items()})),
        (params.extension_weight, percentiles({k: v["extension"] for k, v in evaluations.items()})),
    ]
    known = {k: v for k, v in (preference or {}).items() if k in evaluations}
    if known:
        parts.append((params.final_preference_weight, percentiles(known)))
    total = sum(weight for weight, _ in parts) or 1.0
    return {k: sum(w * ranks.get(k, 0.5) for w, ranks in parts) / total for k in evaluations}


def interleave(
    active: list[int], candidate: list[int], limit: int, seed: int
) -> list[tuple[int, str]]:
    """讓新舊版本輪流選文，回傳 (paper_id, 來源)。

    來源是 active、candidate 或 both。both 代表兩版前段都有這篇，不列入勝負比較。
    seed 請用 run_id，續跑時才會得到相同結果。
    """
    rng = random.Random(seed)
    orders = {"active": list(active), "candidate": list(candidate)}
    tops = {name: set(order[:limit]) for name, order in orders.items()}
    chosen: dict[int, str] = {}
    while len(chosen) < limit:
        before = len(chosen)
        for name in rng.sample(["active", "candidate"], 2):
            pick = next((p for p in orders[name] if p not in chosen), None)
            if pick is not None and len(chosen) < limit:
                shared = pick in tops["active"] and pick in tops["candidate"]
                chosen[pick] = "both" if shared else name
        if len(chosen) == before:
            break
    return list(chosen.items())
