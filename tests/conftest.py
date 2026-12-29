from __future__ import annotations

import pytest

from autolit.core import load_settings, open_db


@pytest.fixture
def settings(tmp_path):
    """使用暫存資料夾的設定，不會碰到真實資料。"""
    settings = load_settings(tmp_path / "data")
    settings.backlog.fast = False  # 只在舊論文看完前開啟，另外測試
    return settings


@pytest.fixture
def db(settings):
    with open_db(settings) as database:
        yield database


@pytest.fixture(autouse=True)
def _forget_failed_hosts():
    from autolit.sources import http

    http._failures.clear()
