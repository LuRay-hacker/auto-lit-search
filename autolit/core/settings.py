"""設定載入：預設值、個人設定，最後是環境變數。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr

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
    backlog_evaluate: int = Field(ge=0)
    backlog_minimum: int = Field(ge=0)
    deep: int = Field(gt=0)
    recommend: int = Field(gt=0)
    backlog: int = Field(ge=0)
    backlog_quiet: int = Field(ge=0)
    min_quality: int = Field(ge=0, le=20)


class LLM(_Section):
    primary: str
    reviewer: str | None = None
    fallback: str | None = None
    timeout_seconds: int = Field(gt=0)
    models: dict[str, str | None] = Field(default_factory=dict)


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
