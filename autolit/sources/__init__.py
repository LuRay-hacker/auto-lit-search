"""M1 來源：抓取論文、判斷發表狀態、補資料與取得全文。"""

from __future__ import annotations

from datetime import date

from autolit.core import Database, FetchReport, Settings


def fetch(
    db: Database,
    settings: Settings,
    *,
    since: date | None = None,
    sources: list[str] | None = None,
) -> FetchReport:
    """抓取論文並寫入資料庫。單一來源失敗時記在 errors，其他來源繼續。"""
    raise NotImplementedError("來源模組尚未完成")


def enrich(db: Database, settings: Settings, paper_ids: list[int]) -> int:
    """補上引用數與發表狀態，回傳更新篇數。"""
    raise NotImplementedError("來源模組尚未完成")


def get_fulltext(db: Database, settings: Settings, paper_id: int) -> str | None:
    """回傳合法免費全文的純文字。沒有免費版時回傳 None；暫時失敗則丟出例外。"""
    raise NotImplementedError("來源模組尚未完成")
