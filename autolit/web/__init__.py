"""M4 介面：本機網頁與 Zotero。"""

from __future__ import annotations

from fastapi import FastAPI

from autolit.core import Settings


def create_app(settings: Settings) -> FastAPI:
    """建立網頁應用程式。每個請求各開一個資料庫連線。"""
    raise NotImplementedError("介面模組尚未完成")
