from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from autolit.core import LLMError, NotLoggedIn, QuotaExhausted, QuotaUnknown
from autolit.llm import codex, update
from autolit.llm.quota import QuotaWindow

NOW = datetime(2027, 3, 1, tzinfo=UTC)


@pytest.fixture
def tools(settings, monkeypatch):
    """模擬 npm 與測試結果。problem 是新版測試時發生的錯誤。"""
    root = settings.data_dir / "tools"
    state = {"problem": None, "installed": []}

    def put(folder, version):
        exe = folder / "node_modules/@openai/codex-win32-x64/vendor/x/bin/codex.exe"
        exe.parent.mkdir(parents=True)
        exe.write_text(version, encoding="utf-8")

    def install(version, folder):
        state["installed"].append(version)
        put(folder, version)

    def verify(db, settings, folder):
        if state["problem"]:
            raise state["problem"]

    put(root, "0.180.0")
    monkeypatch.setattr(
        update,
        "_latest",
        lambda now, skip=(), **k: None if (v := state.get("latest", "0.181.0")) in skip else v,
    )
    monkeypatch.setattr(update, "_install", install)
    monkeypatch.setattr(update, "_verify", verify)
    monkeypatch.setattr(update, "_enough_quota", lambda settings: state.get("quota", True))
    monkeypatch.setattr(update, "_installed", lambda exe: exe.read_text(encoding="utf-8"))
    return state


def in_use(settings):
    return codex.find_codex(settings).read_text(encoding="utf-8")


def test_switches_only_after_the_new_version_passes(db, settings, tools):
    result = update.codex_update(db, settings, now=NOW)
    assert result == {"version": "0.181.0", "updated": True, "from": "0.180.0"}
    assert in_use(settings) == "0.181.0"
    # 一週內不重複檢查，之後只留目前與前一版。
    assert update.codex_update(db, settings, now=NOW + timedelta(days=6)) is None
    for week, version in ((1, "0.182.0"), (2, "0.183.0")):
        tools["latest"] = version
        assert update.codex_update(db, settings, now=NOW + timedelta(days=7 * week))["updated"]
    folders = {p.name for p in (settings.data_dir / "tools").glob("codex-0*")}
    assert folders == {"codex-0.182.0", "codex-0.183.0"} and in_use(settings) == "0.183.0"


def test_keeps_the_old_version_when_the_new_one_fails(db, settings, tools):
    tools["problem"] = LLMError("ChatGPT 回傳的額度不完整")
    result = update.codex_update(db, settings, now=NOW)
    assert result["rejected"] == "0.181.0" and in_use(settings) == "0.180.0"
    assert not (settings.data_dir / "tools" / "codex-0.181.0").exists()
    # 同一版不再重試，更新的版本照樣會試。
    tools["problem"] = None
    assert not update.codex_update(db, settings, now=NOW + timedelta(days=7))["updated"]
    tools["latest"] = "0.182.0"
    assert update.codex_update(db, settings, now=NOW + timedelta(days=14))["updated"]


def test_waits_without_downloading_when_quota_is_low(db, settings, tools):
    tools["quota"] = False
    assert not update.codex_update(db, settings, now=NOW)["updated"]
    assert not tools["installed"]
    tools["quota"] = True
    assert update.codex_update(db, settings, now=NOW + timedelta(days=1))["updated"]


@pytest.mark.parametrize("problem", [KeyError("usedPercent"), QuotaUnknown("格式不同")])
def test_any_error_in_the_check_rejects_the_version(db, settings, tools, problem):
    tools["problem"] = problem
    assert update.codex_update(db, settings, now=NOW)["rejected"] == "0.181.0"
    assert not (settings.data_dir / "tools" / "codex-0.181.0").exists()
    assert not update.codex_update(db, settings, now=NOW + timedelta(days=7))["updated"]
    assert tools["installed"] == ["0.181.0"]


def test_failed_download_is_tried_again(db, settings, tools, monkeypatch):
    install = update._install

    def offline(version, folder):
        raise LLMError("npm 執行失敗")

    monkeypatch.setattr(update, "_install", offline)
    assert "npm" in update.codex_update(db, settings, now=NOW)["why"]
    monkeypatch.setattr(update, "_install", install)
    assert update.codex_update(db, settings, now=NOW + timedelta(days=7))["updated"]


def call(db, ok, error=None):
    db.execute(
        "INSERT INTO llm_calls (provider, model, purpose, ok, seconds, error, created_at) "
        "VALUES ('codex', 'm', 'abstract', ?, 1, ?, ?)",
        (ok, error, f"{NOW + timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}"),
    )


def test_goes_back_when_the_new_version_never_works(db, settings, tools):
    update.codex_update(db, settings, now=NOW)
    later = NOW + timedelta(days=1, hours=1)
    assert update.undo_if_broken(db, settings, now=later) is None
    call(db, 0, "ChatGPT 每週額度剩 9%，暫停使用")
    assert update.undo_if_broken(db, settings, now=later) is None
    call(db, 0, "無法確認訂閱額度，為避免產生費用而停止：格式不同")
    assert update.undo_if_broken(db, settings, now=later)["undone"] == "0.181.0"
    assert in_use(settings) == "0.180.0"
    assert not update.codex_update(db, settings, now=NOW + timedelta(days=8))["updated"]


def test_one_failure_after_success_is_not_the_versions_fault(db, settings, tools):
    update.codex_update(db, settings, now=NOW)
    call(db, 1)
    call(db, 0, "逾時")
    assert update.undo_if_broken(db, settings, now=NOW + timedelta(days=2)) is None


def test_waits_a_few_days_before_using_a_release(monkeypatch):
    times = {
        "created": "2020-01-01T00:00:00.000Z",
        "0.99.0": "2026-01-01T00:00:00.000Z",
        "0.181.0": "2027-02-20T00:00:00.000Z",
        "0.182.0-alpha.1": "2027-02-20T00:00:00.000Z",
        "0.182.0": "2027-02-28T00:00:00.000Z",
    }
    monkeypatch.setattr(update, "_npm", lambda *a, **k: json.dumps(times))
    assert update._latest(NOW) == "0.181.0"


def test_repair_runs_once_a_day_and_never_downloads_a_bad_version_twice(db, settings, tools):
    # 剛檢查過也不必等滿 7 天。
    tools["latest"] = "0.180.0"
    update.codex_update(db, settings, now=NOW)
    tools["latest"], tools["problem"] = "0.181.0", LLMError("壞了")
    assert update.repair(db, settings, now=NOW)["rejected"] == "0.181.0"
    assert update.repair(db, settings, now=NOW + timedelta(minutes=30)) is None
    assert not update.repair(db, settings, now=NOW + timedelta(days=1))["updated"]
    assert tools["installed"] == ["0.181.0"] and in_use(settings) == "0.180.0"
    tools["latest"], tools["problem"] = "0.182.0", None
    assert update.repair(db, settings, now=NOW + timedelta(days=2))["updated"]


def test_new_version_waits_when_it_reads_that_quota_is_gone(db, settings, tools):
    tools["problem"] = QuotaExhausted("ChatGPT 每週額度剩 9%")
    assert update.repair(db, settings, now=NOW)["waiting"]
    tools["problem"] = None
    assert update.repair(db, settings, now=NOW + timedelta(days=1))["updated"]
    assert tools["installed"] == ["0.181.0"]  # 沒有重新下載


@pytest.mark.parametrize(
    ("outcome", "enough"),
    [
        ([QuotaWindow(name="x", remaining=0.5)], True),
        ([QuotaWindow(name="x", remaining=0.1)], False),
        (QuotaExhausted("額度已用完"), False),
        (LLMError("讀不到"), True),
    ],
)
def test_unreadable_quota_is_not_the_same_as_none(settings, monkeypatch, outcome, enough):
    def quota(self):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(codex, "find_codex", lambda settings: settings.data_dir)
    monkeypatch.setattr(codex.CodexProvider, "quota", quota)
    assert update._enough_quota(settings) is enough


def test_untested_versions_do_not_pile_up(db, settings, tools):
    update.codex_update(db, settings, now=NOW)  # 換到 0.181.0
    tools["problem"] = NotLoggedIn("沒有登入")
    root = settings.data_dir / "tools"
    for day in range(1, 11):
        tools["latest"] = f"0.{181 + day}.0"
        assert update.repair(db, settings, now=NOW + timedelta(days=day))["waiting"]
        kept = {p.name for p in root.glob("codex-0*")}
        assert kept == {"codex-0.181.0", f"codex-0.{181 + day}.0"}
    # 最初安裝的那一份和正在用的都還在。
    assert codex.executable(root) and in_use(settings) == "0.181.0"
