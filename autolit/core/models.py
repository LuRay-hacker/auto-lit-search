"""跨模組共用的資料型別。"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator

from autolit.core.text import normalize_arxiv_id, normalize_doi


class PubStatus(StrEnum):
    PREPRINT = "preprint"
    CLAIMED = "claimed"
    PUBLISHED = "published"

    @property
    def rank(self) -> int:
        return ("preprint", "claimed", "published").index(self.value)

    @property
    def label(self) -> str:
        return {
            "preprint": "僅預印本",
            "claimed": "作者自稱已錄取",
            "published": "已正式發表",
        }[self.value]


class Paper(BaseModel):
    """一篇論文。來源模組填好後交給 upsert_paper。"""

    id: int | None = None
    title: str = Field(min_length=1)
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    acl_id: str | None = None
    openalex_id: str | None = None
    venue: str | None = None
    year: int | None = None
    published_at: date | None = None
    pub_status: PubStatus = PubStatus.PREPRINT
    pub_evidence: str | None = None
    landing_url: str | None = None
    pdf_url: str | None = None
    code_url: str | None = None
    citations: int | None = None

    @field_validator("title", "abstract", mode="before")
    @classmethod
    def _collapse_space(cls, value: object) -> object:
        return " ".join(value.split()) if isinstance(value, str) else value

    @field_validator("landing_url", "pdf_url", "code_url")
    @classmethod
    def _web_only(cls, value: str | None) -> str | None:
        # 網址會顯示成連結，只接受網頁位址，避免來源資料夾帶 javascript: 等內容。
        return value if value and value.lower().startswith(("https://", "http://")) else None

    @model_validator(mode="after")
    def _normalize_ids(self) -> Paper:
        self.doi = normalize_doi(self.doi)
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id)
        # arXiv 自動配發的 DOI 代表預印本，只當成 arXiv 編號。
        if self.doi and self.doi.startswith("10.48550/"):
            self.arxiv_id = self.arxiv_id or normalize_arxiv_id(self.doi)
            self.doi = None
        # 只知道年份時，資料來源常填 1 月 1 日。不當成真的日期，避免誤導與錯誤的先後比較。
        # 預印本的日期是投稿日，照實保留。
        day = self.published_at
        if day and self.pub_status is PubStatus.PUBLISHED and (day.month, day.day) == (1, 1):
            self.year = self.year or day.year
            self.published_at = None
        return self


class FetchReport(BaseModel):
    """一次抓取的結果。errors 不為空代表有來源失敗，不能當成「沒有新論文」。"""

    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    by_source: dict[str, int] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)
