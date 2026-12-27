"""排序版本的參數。由 M5 寫入 ranker_versions.params，M2 只讀取。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from autolit.core import Database


class Preference(BaseModel):
    """邏輯迴歸係數。只在向量模型相同時使用。"""

    embedding_model: str
    coef: list[float]
    intercept: float = 0.0


class RankerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bm25_weight: float = Field(1.0, ge=0)
    vector_weight: float = Field(1.0, ge=0)
    preference_weight: float = Field(1.0, ge=0)
    novelty_weight: float = Field(1.0, ge=0)
    extension_weight: float = Field(1.0, ge=0)
    extra_terms: list[str] = Field(default_factory=list)
    preference: Preference | None = None


def active_version(db: Database) -> int:
    return db.one("SELECT id FROM ranker_versions WHERE status = 'active'")["id"]


def load_params(db: Database, version_id: int) -> RankerParams:
    row = db.one("SELECT params FROM ranker_versions WHERE id = ?", (version_id,))
    return RankerParams.model_validate_json(row["params"])
