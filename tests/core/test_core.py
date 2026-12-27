from __future__ import annotations

import pytest

from autolit.core import (
    LLMError,
    QuotaExhausted,
    complete_and_log,
    load_settings,
    open_db,
    quote_in_text,
)
from autolit.core.llm import FakeProvider
from autolit.core.schema import MIGRATIONS
from autolit.core.text import author_key, title_key

SCHEMA = {
    "type": "object",
    "required": ["score"],
    "properties": {"score": {"type": "integer"}},
}


def test_reopening_database_keeps_one_active_ranker(settings):
    for _ in range(2):
        with open_db(settings) as db:
            assert db.one("PRAGMA user_version")[0] == len(MIGRATIONS)
            assert db.one("SELECT count(*) FROM ranker_versions WHERE status = 'active'")[0] == 1


def test_local_config_overrides_one_value(tmp_path):
    (tmp_path / "config.local.yaml").write_text("funnel: {weekly: 5}", encoding="utf-8")
    settings = load_settings(tmp_path)
    assert (settings.funnel.weekly, settings.funnel.explore) == (5, 2)


def test_secrets_are_hidden_in_output(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    settings = load_settings(tmp_path)
    assert settings.secret("GEMINI_API_KEY") == "not-a-real-key"
    assert "not-a-real-key" not in repr(settings)


def test_keys_ignore_latex_greek_and_name_order():
    assert title_key(r"$\alpha$-RAG: Études") == title_key("α-RAG études")
    assert author_key("Müller, Jörg") == author_key("Jorg Muller")


def test_quotes_must_exist_in_source():
    source = "We propose a dual-tree in-\ndex that improves multihop reasoning."
    assert quote_in_text("a dual-tree index that improves", source)
    assert not quote_in_text("a dual-tree index that solves", source)
    assert not quote_in_text("We propose", source)


def test_model_calls_are_validated_and_logged(db):
    assert complete_and_log(db, FakeProvider({"score": 1}), "p", SCHEMA, purpose="t").data
    with pytest.raises(LLMError):
        complete_and_log(db, FakeProvider({"score": "x"}), "p", SCHEMA, purpose="t")
    with pytest.raises(QuotaExhausted):
        complete_and_log(db, FakeProvider(QuotaExhausted("用完")), "p", SCHEMA, purpose="t")
    assert [r["ok"] for r in db.all("SELECT ok FROM llm_calls ORDER BY id")] == [1, 0, 0]
