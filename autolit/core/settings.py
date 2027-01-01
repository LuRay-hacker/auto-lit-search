"""設定載入：預設值、個人設定，最後是環境變數。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parents[2]
SECRET_NAMES = ("OPENALEX_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "GEMINI_API_KEY", "CONTACT_EMAIL")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Topics(_Section):
    description: str
    core_terms: list[str]
    adjacent_terms: list[str]


class Combined(_Section):
    """詞組同時出現才算符合，避免 memory、retrieval 這類常見字單獨成立。"""

    title: list[str] = Field(min_length=1)
    with_: list[str] = Field(min_length=1, alias="with")
    without: list[str] = Field(default_factory=list)


class Sources(_Section):
    arxiv_categories: list[str]
    since_days: int = Field(gt=0)
    acl_events: list[str]
    paperlists: list[str]
    match_phrases: list[str] = Field(default_factory=list)
    match_combined: list[Combined] = Field(default_factory=list)


class Funnel(_Section):
    prefilter: int = Field(gt=0)
    abstract_keep: int = Field(gt=0)
    abstract_explore: int = Field(ge=0)
    deep_keep: int = Field(gt=0)
    weekly: int = Field(gt=0)
    explore: int = Field(ge=0)
    min_relevance: int = Field(ge=0, le=10)
    max_per_topic: int = Field(gt=0)
    max_per_team: int = Field(gt=0)


class Daily(_Section):
    """每日模式的上限。其餘規則沿用 funnel。"""

    evaluate: int = Field(gt=0)
    evaluate_most: int = Field(gt=0)
    deep: int = Field(gt=0)
    recommend: int = Field(gt=0)
    min_quality: float = Field(ge=0, le=20)


class Backlog(_Section):
    """舊論文庫每天評估的量。"""

    daily: int = Field(ge=0)
    batch: int = Field(gt=0)
    min_quality: int = Field(ge=0, le=20)
    judge: int | None = Field(None, ge=0)
    # 盡快看完：除了每天的新論文，其餘額度都用來看舊論文。看完後自動恢復平常的分配。
    fast: bool = False


class Coverage(_Section):
    """每週漏抓檢查。"""

    limit: int = Field(ge=0)
    model: str | None = None


# xhigh 只有部分模型支援。
Effort = Literal["low", "medium", "high", "xhigh"]


class LLM(_Section):
    # 評分與讀全文。
    primary: str
    # 摘要初篩。沒有設定時由 primary 一起做。
    screen: str | None = None
    # 初篩模型的分數加上多少，才和 primary 的尺度一致。由兩邊都評過的論文算出。
    screen_shift: dict[Literal["relevance", "novelty", "extension"], float] = Field(
        default_factory=dict
    )
    # 使用者要求暫停的來源。完全不執行它的程式，包含查額度、更新與修復；需要它的工作排隊等恢復。
    paused: list[str] = Field(default_factory=list)
    # 只沿用摘要評估、系統不會呼叫的來源，例如人工安排其他模型補做的那一批。
    accepted: list[str] = Field(default_factory=list)
    # AI 專家：只判斷值不值得讀，沒有它時推薦照常產生。
    expert: str | None = None
    fallback: str | None = None
    # 來源審核員，寫成「來源/模型」。不能用時會等到恢復，不改用其他模型。null 代表不審核。
    auditor: str | None = Field(None, pattern="^[a-z]+/.+$")
    timeout_seconds: int = Field(gt=0)
    models: dict[str, str | None] = Field(default_factory=dict)
    # 主要模型停用或不在方案內時，依序改用的模型。
    backup_models: dict[str, list[str]] = Field(default_factory=dict)
    # AI 專家連續多天不能用時，依序改用的「來源/模型」。
    expert_backups: list[str] = Field(default_factory=list)
    # 已經看過的模型。清單出現其他模型時會提醒使用者，不自動更換。
    known_models: dict[str, list[str]] = Field(default_factory=dict)
    # 各步驟的投入程度。沒有列出的步驟用 medium。
    effort: dict[str, Effort] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _old_name(cls, data: Any) -> Any:
        """2026-12-29 取消複查，設定名稱由 reviewer 改成 expert。舊的本機設定仍可使用。"""
        if isinstance(data, dict) and "reviewer" in data:
            data = dict(data)
            data["expert"] = data.pop("reviewer")
        return data

    @property
    def screeners(self) -> tuple[str, ...]:
        """摘要評估採用哪些來源的結果。兩邊都評過時以第一個（primary）為準。"""
        if self.screen and self.screen != self.primary:
            return (self.primary, self.screen)
        return (self.primary,)

    @property
    def readable(self) -> tuple[str, ...]:
        """讀取摘要評估時承認的所有來源，包含系統不會呼叫的。"""
        return tuple(dict.fromkeys((*self.screeners, *self.accepted)))

    @model_validator(mode="after")
    def _careful_auditor(self) -> LLM:
        """使用者 2026-12-31 指定審核員的投入程度至少要 high。"""
        if self.auditor and self.effort.get("audit") not in ("high", "xhigh"):
            raise ValueError("llm.effort.audit 必須是 high 或 xhigh")
        return self


class Embedding(_Section):
    base_url: str
    model: str


class Web(_Section):
    host: str
    port: int


class Settings(_Section):
    topics: Topics
    sources: Sources
    funnel: Funnel
    daily: Daily
    backlog: Backlog
    coverage: Coverage
    llm: LLM
    embedding: Embedding
    web: Web
    data_dir: Path
    secrets: dict[str, SecretStr] = Field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "autolit.sqlite"

    def secret(self, name: str) -> str | None:
        value = self.secrets.get(name)
        return value.get_secret_value() if value else None


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if both else value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = (
        line.split("=", 1)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    return {k.strip(): v.strip().strip("\"'") for k, v in pairs}


def load_settings(data_dir: Path | None = None) -> Settings:
    data_dir = Path(data_dir or os.environ.get("AUTOLIT_DATA_DIR") or ROOT / "data").resolve()
    values = _merge(
        _read_yaml(ROOT / "config" / "default.yaml"), _read_yaml(data_dir / "config.local.yaml")
    )
    env = {**_read_env_file(ROOT / ".env"), **os.environ}
    secrets = {name: env[name] for name in SECRET_NAMES if env.get(name)}
    return Settings(**{**values, "data_dir": data_dir, "secrets": secrets})
