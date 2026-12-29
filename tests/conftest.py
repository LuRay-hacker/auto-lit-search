from __future__ import annotations

import pytest

from autolit.core import LLMError, load_settings, open_db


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


@pytest.fixture(autouse=True)
def _no_real_tools(request, monkeypatch):
    """單元測試不下載新版，也不呼叫真正的模型工具。需要時各測試自行替換。"""
    if request.node.get_closest_marker("live"):
        return
    from autolit.iterate import weekly
    from autolit.llm import antigravity, codex, update

    def blocked(*args, **kwargs):
        raise LLMError("單元測試不執行外部工具")

    # 沒有網路時不會去找新版。需要連線的測試自行替換。
    monkeypatch.setattr(weekly, "_reachable", lambda *args: False)
    for module, name in ((update, "_npm"), (codex, "_rpc"), (codex, "run"), (antigravity, "run")):
        monkeypatch.setattr(module, name, blocked)
