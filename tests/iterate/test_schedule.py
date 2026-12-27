from __future__ import annotations

import sys

import pytest

from autolit.core.settings import ROOT
from autolit.iterate import schedule

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="只支援 Windows")


@pytest.mark.live
def test_task_can_be_created_and_removed(monkeypatch):
    """用測試名稱建立真實排程，確認內容後立刻刪除。"""
    monkeypatch.setattr(schedule, "TASK", "autolit-test")
    assert schedule.status() is None
    try:
        schedule.enable("daily")
        state = schedule.status()
        assert state["state"] == "Ready" and state["next"]
        assert state["mode"] == "daily" and state["repeat"] == "PT15M"
        assert state["triggers"] == 2  # 定期檢查與登入
        schedule.enable("weekly")
        assert schedule.status()["mode"] == "weekly"
        assert state["folder"] == str(ROOT)  # 中文路徑要完整保留
    finally:
        schedule.disable()
    assert schedule.status() is None


def test_windowless_run_writes_a_log(tmp_path, monkeypatch):
    from autolit import cli

    monkeypatch.setenv("AUTOLIT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["autolit", "init"])
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0
    sys.stdout.close()
    assert "資料庫已就緒" in next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8")


def test_checks_that_are_not_due_leave_no_log(tmp_path, monkeypatch):
    from autolit import cli, iterate

    monkeypatch.setenv("AUTOLIT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["autolit", "daily", "--if-due"])
    monkeypatch.setattr(iterate, "ready", lambda settings: False)
    monkeypatch.setattr(iterate, "run_weekly", lambda *a: pytest.fail("沒有網路時不該執行"))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0
    sys.stdout.close()
    assert next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8") == ""
