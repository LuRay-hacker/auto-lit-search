from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from autolit import llm
from autolit.core import LLMError, QuotaExhausted, complete_and_log
from autolit.core.llm import FakeProvider
from autolit.llm import antigravity, codex, get_llm
from autolit.llm.process import clean_env, run
from autolit.llm.quota import QuotaGuard, QuotaWindow

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["count", "note"],
    "properties": {"count": {"type": "integer"}, "note": {"type": "string"}},
}


PLENTY = [QuotaWindow(name="測試", remaining=1.0)]


def lines(*events):
    return "\n".join(json.dumps(e) for e in events)


@pytest.fixture
def codex_llm(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(codex, "find_codex", lambda _: tmp_path / "codex")
    monkeypatch.setattr(codex.CodexProvider, "quota", lambda _: PLENTY)
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: {"account": {"type": "chatgpt"}})
    return codex.CodexProvider(settings)


@pytest.fixture
def agy_llm(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(antigravity, "find_agy", lambda: tmp_path / "agy")
    monkeypatch.setattr(antigravity.AntigravityProvider, "quota", lambda _: PLENTY)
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


def test_antigravity_retries_once_when_a_tool_is_denied(agy_llm, monkeypatch):
    done = {"status": "SUCCESS", "structured_output": {"count": 1, "note": "x"}}
    replies = [{"status": "SUCCESS", "error": "command was auto-denied"}, done]
    sent = []

    def fake(args, **kwargs):
        assert "--dangerously-skip-permissions" not in args and "--sandbox" in args
        sent.append(json.loads(kwargs["stdin"])["message"]["content"])
        return 0, lines({"event": "result", "result": replies.pop(0)}), ""

    monkeypatch.setattr(antigravity, "run", fake)
    assert agy_llm.complete_json("p", SCHEMA).data["count"] == 1
    assert len(sent) == 2 and "不要執行指令" in sent[0]


def test_low_quota_stops_before_calling():
    guard = QuotaGuard(lambda: [QuotaWindow(name="測試", remaining=0.09)])
    with pytest.raises(QuotaExhausted):
        guard.check()


def test_unknown_quota_stops_to_avoid_charges():
    def broken():
        raise LLMError("x")

    for read in (broken, lambda: []):
        with pytest.raises(QuotaExhausted, match="避免產生費用"):
            QuotaGuard(read).check()


@pytest.mark.parametrize("account", [{"type": "apiKey"}, None])
def test_codex_refuses_pay_per_use_login(codex_llm, monkeypatch, account):
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: {"account": account})
    monkeypatch.setattr(codex, "run", lambda *a, **k: pytest.fail("不該呼叫模型"))
    with pytest.raises(LLMError, match="避免產生費用") as caught:
        codex_llm.complete_json("p", SCHEMA)
    assert caught.value.code == "login"


def test_antigravity_never_uses_credits(agy_llm, monkeypatch):
    def fake(args, **kwargs):
        assert json.loads(args[args.index("--settings") + 1]) == {"useG1Credits": False}
        done = {"status": "SUCCESS", "structured_output": {"count": 1, "note": "x"}}
        return 0, lines({"event": "result", "result": done}), ""

    monkeypatch.setattr(antigravity, "run", fake)
    assert agy_llm.complete_json("p", SCHEMA).data["count"] == 1


def test_keys_are_not_passed_to_tools(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("gemini_api_key", "x")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "1")
    names = {k.upper() for k in clean_env()}
    assert not names & {"OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"}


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
@pytest.mark.parametrize("role", ["primary", "expert"])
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


WINDOW = {"usedPercent": 20, "windowDurationMins": 10080}
NO_CREDITS = {"hasCredits": False}


@pytest.mark.parametrize(
    ("reply", "count"),
    [
        ({"rateLimits": {"primary": WINDOW, "secondary": WINDOW}}, 2),
        # 方案只有一個時段：官方說可用、也沒有點數可扣，就能繼續。
        (
            {
                "ordinaryUsageAllowed": True,
                "rateLimits": {"primary": None, "secondary": WINDOW, "credits": NO_CREDITS},
            },
            1,
        ),
        ({"rateLimits": {"primary": None, "secondary": WINDOW, "credits": NO_CREDITS}}, None),
        ({"ordinaryUsageAllowed": True, "rateLimits": {"secondary": WINDOW}}, None),
        (
            {
                "ordinaryUsageAllowed": False,
                "rateLimits": {"primary": WINDOW, "secondary": WINDOW},
            },
            None,
        ),
    ],
)
def test_codex_incomplete_quota_stops(settings, monkeypatch, tmp_path, reply, count):
    monkeypatch.setattr(codex, "find_codex", lambda _: tmp_path / "codex")
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: reply)
    llm = codex.CodexProvider(settings)
    if count is None:
        with pytest.raises(QuotaExhausted):
            QuotaGuard(llm.quota).check()
    else:
        assert len(llm.quota()) == count


def test_retired_models_are_replaced(settings, monkeypatch):
    class Listed(FakeProvider):
        name = "listed"

        def __init__(self, settings):
            super().__init__({})
            self.model = settings.llm.models["listed"]

        def models(self):
            return ["newest", "second"]

    monkeypatch.setitem(llm.PROVIDERS, "listed", Listed)
    settings.llm.primary, settings.llm.models["listed"] = "listed", "retired"
    # 備用的也停用時，用官方清單的第一個。
    settings.llm.backup_models["listed"] = ["also-retired"]
    assert get_llm(settings, "primary").model == "newest"
    settings.llm.backup_models["listed"] = ["also-retired", "second"]
    assert get_llm(settings, "primary").model == "second"
    assert llm.build(settings, "listed", "chosen").model == "chosen"


@pytest.mark.parametrize(
    ("credits", "stop"),
    [(NO_CREDITS, 0), ({"hasCredits": True}, 0.1), ({}, 0.1), (None, 0.1),
     ({"hasCredits": False, "unlimited": True}, 0.1),
     (NO_CREDITS | {"balance": "0"}, 0), (NO_CREDITS | {"balance": "0.00"}, 0),
     (NO_CREDITS | {"balance": "12.5"}, 0.1), (NO_CREDITS | {"balance": "-3"}, 0.1),
     (NO_CREDITS | {"balance": "?"}, 0.1)],
)  # fmt: skip
def test_quota_is_used_up_only_when_there_are_no_credits(
    settings, tmp_path, monkeypatch, credits, stop
):
    monkeypatch.setattr(codex, "find_codex", lambda _: tmp_path / "codex")
    llm, used = codex.CodexProvider(settings), {"usedPercent": 95}
    reply = {"rateLimits": {"primary": used, "secondary": used, "credits": credits}}
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: reply)
    guard = QuotaGuard(llm.quota)
    assert {w.stop for w in llm.quota()} == {stop}
    if stop:
        with pytest.raises(QuotaExhausted):
            guard.check()
    else:
        guard.check()
        used["usedPercent"] = 100
        with pytest.raises(QuotaExhausted):
            QuotaGuard(llm.quota).check()


def test_reached_limit_still_tells_when_it_resets(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "find_codex", lambda _: tmp_path / "codex")
    llm = codex.CodexProvider(settings)
    late = {"usedPercent": 99, "resetsAt": 1798555571}
    limits = {"primary": late, "secondary": WINDOW, "credits": NO_CREDITS}
    reply = {"rateLimits": limits | {"rateLimitReachedType": "rate_limit_reached"}}
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: reply)
    short, weekly = llm.quota()
    assert short.remaining == 0 and short.resets_at and weekly.remaining == 0.8


@pytest.mark.parametrize(
    ("message", "left", "code"),
    [("You've hit your usage limit.", 0.5, "quota"), ("odd", 0, "quota"), ("odd", 0.5, "model")],
)
def test_running_out_during_a_call(codex_llm, monkeypatch, message, left, code):
    failed = json.dumps({"type": "turn.failed", "error": {"message": message}})
    monkeypatch.setattr(codex, "_rpc", lambda *a, **k: {"account": {"type": "chatgpt"}})
    monkeypatch.setattr(codex, "run", lambda *a, **k: (1, failed, ""))
    monkeypatch.setattr(
        codex_llm, "quota", lambda: [QuotaWindow(name="x", remaining=left, stop=0.0)]
    )
    with pytest.raises(LLMError) as caught:
        codex_llm.complete_json("p", SCHEMA)
    assert caught.value.code == code


def test_gemini_week_can_be_used_up_but_not_five_hours(settings, monkeypatch):
    groups = [
        {
            "name": "Gemini",
            "buckets": [
                {"window": "weekly", "remaining_fraction": 0.01},
                {"window": "five_hour", "remaining_fraction": 0.5},
            ],
        }
    ]
    reply = json.dumps({"command": {"data": {"groups": groups}}})
    monkeypatch.setattr(antigravity, "find_agy", lambda: Path("agy"))
    monkeypatch.setattr(antigravity, "run", lambda *a, **k: (0, reply, ""))
    provider = antigravity.AntigravityProvider(settings)
    assert [w.stop for w in provider.quota()] == [0.0, 0.1]
    provider._quota.check()
    groups[0]["buckets"][0]["remaining_fraction"] = 0.0
    reply = json.dumps({"command": {"data": {"groups": groups}}})
    with pytest.raises(QuotaExhausted):
        antigravity.AntigravityProvider(settings)._quota.check()
