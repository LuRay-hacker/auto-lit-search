from __future__ import annotations

import gzip
import json
import os
from datetime import date

import pytest

from autolit.core import LLMError, activity, complete_and_log, open_db
from autolit.core.llm import LLMResult

SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
SECRET = "sk-" + "a1B2" * 8


class Model:
    name, model = "codex", "wanted"

    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, prompt, schema, *, purpose):
        if isinstance(self.reply, Exception):
            raise self.reply
        return LLMResult(data=self.reply, provider=self.name, model="actual", seconds=0)


@pytest.fixture
def db(settings):
    with open_db(settings) as conn:
        yield conn


def _events(settings):
    text = "".join(
        p.read_text(encoding="utf-8")
        for p in (settings.data_dir / "activity").glob("*/events.jsonl")
    )
    return [json.loads(line) for line in text.splitlines() if line]


def _content(settings):
    [path] = (settings.data_dir / "activity").glob("*/calls/*.json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


def test_call_keeps_what_was_sent_and_the_reply(settings, db):
    complete_and_log(db, Model({"text": "回覆"}), "指令", SCHEMA, purpose="t", papers={3: 0, 4: 0})
    start, end = _events(settings)
    assert (start["state"], start["model"], start["papers"]) == ("start", "wanted", [3, 4])
    assert (end["state"], end["model"], end["ok"]) == ("end", "actual", True)
    assert _content(settings) == {"prompt": "指令", "reply": {"text": "回覆"}}


def test_secrets_and_own_notes_are_masked(settings, db):
    db.execute("INSERT INTO papers (title, title_key, pub_status) VALUES ('T', 't', 'preprint')")
    db.execute(
        "INSERT INTO feedback (paper_id, context, note, rater) "
        "VALUES (1, 'weekly', '我的私人想法\n第二行', 'user')"
    )
    prompt = json.dumps({"n": "我的私人想法\n第二行", "m": "me@example.com"}, ensure_ascii=False)
    error = LLMError(f"account_id: abcdef123456 {SECRET} C:\\Users\\Someone\\x")
    with pytest.raises(LLMError):
        complete_and_log(db, Model(error), prompt, SCHEMA, purpose="t")
    saved = json.dumps([_events(settings), _content(settings)], ensure_ascii=False)
    for private in ("私人想法", "me@example.com", "abcdef123456", SECRET, "Someone"):
        assert private not in saved


def test_failed_recording_never_stops_the_flow(settings, db):
    # 資料夾的位置被檔案占住，什麼都寫不進去。
    (settings.data_dir / "activity").write_text("", encoding="utf-8")
    assert complete_and_log(db, Model({"text": "a"}), "p", SCHEMA, purpose="t").data
    activity.plan(db, "abstract", [1])
    activity.prune(settings.data_dir / "activity")
    assert db.one("SELECT ok FROM llm_calls")["ok"] == 1


def test_prune_removes_only_own_old_files(settings, monkeypatch):
    folder = settings.data_dir / "activity"
    call = "0" * 32 + ".json.gz"
    for day in ("2026-11-01", "2026-12-26", "2026-12-27", "2026-12-28", "notes"):
        (folder / day / "calls").mkdir(parents=True)
        (folder / day / "calls" / call).write_bytes(b"x" * 100)
        (folder / day / "events.jsonl").write_bytes(b"x" * 100)
    (folder / "2026-11-01" / "mine.txt").write_text("keep", encoding="utf-8")
    today = date(2026, 12, 28)
    activity.prune(folder, today=today)
    assert os.listdir(folder / "2026-11-01") == ["mine.txt"]
    assert (folder / "2026-12-26" / "calls" / call).exists()
    # 超過總量時從最舊的刪起，當天的保留。
    monkeypatch.setattr(activity, "MAX_BYTES", 400)
    activity.prune(folder, today=today)
    assert sorted(os.listdir(folder)) == ["2026-11-01", "2026-12-27", "2026-12-28", "notes"]


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("client_secret=abcDEF123456", "abcDEF123456"),
        ('"client_secret": "abcDEF123456"', "abcDEF123456"),
        ("key AKIA" + "ABCD1234EFGH5678", "ABCD1234EFGH5678"),
        ("xoxb-" + "123456789012-abcdef", "123456789012-abcdef"),
        ("/c/Users/Someone/x", "Someone"),
        ("C:\\\\Users\\\\Someone\\\\x", "Someone"),
    ],
)
def test_more_secret_forms_are_masked(text, secret):
    assert secret not in activity.redact(text)


def test_ordinary_text_is_not_masked():
    text = "Users of the api/users/list endpoint keep a secret; tokens: 4096 per session"
    assert activity.redact(text) == text
