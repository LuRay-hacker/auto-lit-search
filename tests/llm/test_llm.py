from __future__ import annotations

import json
import sys

import pytest

from autolit.core import LLMError, QuotaExhausted, complete_and_log
from autolit.llm import antigravity, codex, get_llm
from autolit.llm.process import clean_env, run
from autolit.llm.quota import QuotaGuard, QuotaWindow

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["count", "note"],
    "properties": {"count": {"type": "integer"}, "note": {"type": "string"}},
}


def lines(*events):
    return "\n".join(json.dumps(e) for e in events)


@pytest.fixture
def codex_llm(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(codex, "find_codex", lambda _: tmp_path / "codex")
    monkeypatch.setattr(codex.CodexProvider, "quota", lambda _: [])
    return codex.CodexProvider(settings)


@pytest.fixture
def agy_llm(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(antigravity, "find_agy", lambda: tmp_path / "agy")
    monkeypatch.setattr(antigravity.AntigravityProvider, "quota", lambda _: [])
    return antigravity.AntigravityProvider(settings)


def test_codex_success_after_transient_error(codex_llm, monkeypatch):
    def fake(args, *, cwd, timeout, stdin):
        assert stdin == "提示" and "read-only" in args
        (cwd / "answer.json").write_text('{"count": 1, "note": "好"}', encoding="utf-8")
        done = {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}}
        return 0, lines({"type": "error", "message": "Reconnecting"}, done), ""

    monkeypatch.setattr(codex, "run", fake)
    result = codex_llm.complete_json("提示", SCHEMA)
    assert (result.data["note"], result.input_tokens) == ("好", 5)


@pytest.mark.parametrize(
    ("message", "kind"),
    [("You've hit your usage limit.", QuotaExhausted), ("model not found", LLMError)],
)
def test_codex_failures(codex_llm, monkeypatch, message, kind):
    out = lines({"type": "turn.failed", "error": {"message": message}})
    monkeypatch.setattr(codex, "run", lambda *a, **k: (1, out, ""))
    with pytest.raises(LLMError) as caught:
        codex_llm.complete_json("p", SCHEMA)
    assert type(caught.value) is kind


def test_antigravity_success_without_output_is_an_error(agy_llm, monkeypatch):
    out = lines({"event": "result", "result": {"status": "SUCCESS", "response": ""}})
    monkeypatch.setattr(antigravity, "run", lambda *a, **k: (0, out, "auto-denied"))
    with pytest.raises(LLMError, match="auto-denied"):
        agy_llm.complete_json("p", SCHEMA)


def test_low_quota_stops_before_calling():
    guard = QuotaGuard(lambda: [QuotaWindow(name="測試", remaining=0.01)])
    with pytest.raises(QuotaExhausted):
        guard.check()


def test_unreadable_quota_does_not_block():
    def broken():
        raise LLMError("x")

    QuotaGuard(broken).check()


def test_keys_are_not_passed_to_tools(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("gemini_api_key", "x")
    assert not {k.upper() for k in clean_env()} & {"OPENAI_API_KEY", "GEMINI_API_KEY"}


def test_timeout_and_unicode(tmp_path):
    echo = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
    assert run([sys.executable, "-c", echo], cwd=tmp_path, timeout=20, stdin="中文")[1] == "中文"
    with pytest.raises(LLMError, match="秒沒有完成"):
        run([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout=0.5)


def test_unknown_or_missing_role(settings):
    with pytest.raises(LLMError):
        get_llm(settings, "fallback")
    settings.llm.primary = "nope"
    with pytest.raises(LLMError):
        get_llm(settings, "primary")


@pytest.mark.live
@pytest.mark.parametrize("role", ["primary", "reviewer"])
def test_real_long_prompt(db, settings, role, monkeypatch):
    """實際呼叫一次。提示超過 Windows 命令列上限，確認長文可以送達。"""
    from autolit.core import load_settings

    real = load_settings()
    prompt = (
        "計算下文中「斑馬」出現幾次，寫入 count；note 用繁體中文寫一句話。不要使用工具。\n"
        + "貓、狗、鳥。" * 7000
        + "斑馬、貓、斑馬、狗、斑馬。"
    )
    result = complete_and_log(db, get_llm(real, role), prompt, SCHEMA, purpose="test")
    assert result.data["count"] == 3
    row = db.one("SELECT ok, input_tokens FROM llm_calls")
    assert row["ok"] == 1 and row["input_tokens"] > 10000
