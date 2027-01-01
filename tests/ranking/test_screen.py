"""摘要初篩交給 Gemini 後的行為。"""

from __future__ import annotations

import json
import re
import zlib
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from autolit import llm, ranking, sources
from autolit.core import LLMError, Paper, QuotaExhausted, upsert_paper
from autolit.core.llm import FakeProvider
from autolit.iterate import blindtest, expert, learning, spot_check, status
from autolit.llm.quota import QuotaWindow
from autolit.ranking import abstract_eval, backlog, budget, embedding

TOPICS = [t for t in abstract_eval.TOPICS if t != "other"]


def fake_embed(settings, texts):
    """以雜湊詞袋代替真正的向量，讓用詞相近的文字也相近。"""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for row, text in zip(out, texts, strict=True):
        for word in re.findall(r"\w+", text.lower()):
            row[zlib.crc32(word.encode()) % 256] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def _embed(monkeypatch):
    monkeypatch.setattr(embedding, "embed", fake_embed)


def papers_in(prompt):
    return json.loads(prompt[prompt.rindex("\n[") :])


def judge(prompt, **override):
    out = []
    for p in papers_in(prompt):
        off = p["title"].startswith("Protein")
        words = p["abstract"].split()
        out.append(
            {
                "id": p["id"],
                "relevance": 1 if off else 8,
                "novelty": p["id"] % 11,
                "novelty_type": "new_mechanism",
                "extension": dict.fromkeys(abstract_eval.EXTENSION_ITEMS, p["id"] % 3),
                "topic": TOPICS[p["id"] % len(TOPICS)],
                "plain_zh": "白話",
                "did_zh": "提出新的檢索\n機制。",
                "idea_zh": "推測",
                "novelty_quote": " ".join(words[:8]),
                "extension_quote": " ".join(words[-8:]),
                **override,
            }
        )
    return {"papers": out}


@pytest.fixture
def no_fulltext(monkeypatch):

    def get(db, settings, paper_id):
        return None

    monkeypatch.setattr(sources, "get_fulltext", get)


def provider(name, answer=judge, week=0.9, hours=0.9):
    model = FakeProvider(answer)
    model.name = name
    soon = datetime.now(UTC) + timedelta(hours=2)
    model.quota = lambda: [
        QuotaWindow(name="每週", remaining=week, resets_at=soon + timedelta(days=3), stop=0.0),
        QuotaWindow(name="5 小時", remaining=hours, resets_at=soon, stop=0.1),
    ]
    return model


@pytest.fixture
def screened(settings):
    settings.llm.primary, settings.llm.screen = "codex", "antigravity"
    settings.daily.min_quality = 12
    return settings


def add(db, count, backlog=0):
    ids = []
    for i in range(count):
        words = f"m{i} a{i} b{i} c{i}"
        paper = Paper(
            title=f"Retrieval-augmented generation method {i}",
            abstract=f"We propose mechanism {words} for retrieval augmented generation. "
            f"Our method still fails on long questions of type {i} which we leave open.",
            authors=[f"Author{i} Name{i}"],
            arxiv_id=f"2612.{i:05d}",
            published_at=date.today() - timedelta(days=1),
        )
        ids.append(upsert_paper(db, paper, source="arxiv", external_id=str(i))[0])
    db.execute("UPDATE papers SET backlog = ?", (backlog,))
    return ids


def scores(novelty):
    return lambda prompt: judge(
        prompt, novelty=novelty, extension=dict.fromkeys(abstract_eval.EXTENSION_ITEMS, 1)
    )


def providers_of(db, stage="abstract"):
    rows = db.all("SELECT provider, count(*) FROM evaluations WHERE stage = ? GROUP BY 1", (stage,))
    return {row[0]: row[1] for row in rows}


def test_every_new_paper_is_screened_by_the_other_model(db, screened, no_fulltext):
    add(db, 90)
    primary, screener = provider("codex"), provider("antigravity")
    ranking.recommend(db, screened, primary, depth="deep", limit=15, daily=True, screener=screener)
    assert providers_of(db) == {"antigravity": 90} and not primary.prompts


def test_scores_are_stored_on_the_primary_scale(db, screened):
    screened.llm.screen_shift = {"relevance": 0.5, "novelty": -1.24, "extension": -20}
    ids = add(db, 3)
    done = ranking.pipeline.evaluate_abstracts(
        db, screened, provider("antigravity", scores(7)), ranking.pipeline.get_papers(db, ids)
    )
    assert {r["novelty"] for r in done.values()} == {5.8}
    assert all(r["extension"] == 0 and r["raw"]["novelty"] == 7 for r in done.values())


def test_primary_scores_win_and_are_not_redone(db, screened):
    ids = add(db, 4)
    papers = ranking.pipeline.get_papers(db, ids)
    screener, primary = provider("antigravity", scores(3)), provider("codex", scores(9))
    abstract_eval.evaluate_abstracts(db, screened, primary, papers[:2])
    done = abstract_eval.evaluate_abstracts(db, screened, screener, papers)
    assert [done[pid]["novelty"] for pid in ids] == [9, 9, 3, 3]
    # 抽查時，主分析模型會重評初篩模型評過的。
    assert (
        abstract_eval.evaluate_abstracts(db, screened, primary, papers[2:])[ids[2]]["novelty"] == 9
    )
    assert learning.load_evaluations(db, screened, ids)[ids[3]]["novelty"] == 9
    assert backlog.waiting(db, screened.llm.screeners) == []


def test_new_papers_wait_for_the_five_hour_window(db, screened, no_fulltext):
    add(db, 30)
    args = {"depth": "deep", "limit": 15, "daily": True}
    primary = provider("codex")
    with pytest.raises(QuotaExhausted):
        ranking.recommend(
            db, screened, primary, screener=provider("antigravity", hours=0.1), **args
        )
    # 每週的也用完時照常完成，論文排隊等重置，不改用主分析模型。
    ranking.recommend(db, screened, primary, screener=provider("antigravity", week=0.0), **args)
    assert providers_of(db) == {} and not primary.prompts


def test_running_out_midway_keeps_what_was_done(db, screened, no_fulltext):
    add(db, 30)
    screener = provider("antigravity")
    full = screener.quota

    def answer(prompt):
        if len(screener.prompts) > 1:
            screener.quota = provider("antigravity", week=0.0).quota
            raise QuotaExhausted("額度剩 0%")
        return judge(prompt)

    screener.reply = answer
    args = {"depth": "deep", "limit": 15, "daily": True, "screener": screener}
    run = ranking.recommend(db, screened, provider("codex"), **args)
    assert db.one("SELECT status FROM runs WHERE id = ?", (run,))[0] == "done"
    assert 0 < providers_of(db)["antigravity"] < 30
    screener.reply, screener.quota = judge, full
    ranking.recommend(db, screened, provider("codex"), **args)
    assert providers_of(db) == {"antigravity": 30}


def test_old_papers_leave_quota_for_new_ones(db, screened):
    add(db, 30, backlog=1)
    low, high = provider("antigravity", week=0.05), provider("antigravity")
    assert backlog.evaluate(db, screened, low)["evaluated"] == 0
    result = backlog.evaluate(db, screened, high)
    assert result["evaluated"] == 30 and result["code"] is None
    assert backlog.evaluated_on(db, screened.llm.screeners, backlog.day_of(datetime.now(UTC))) == 30


def test_daily_share_includes_screening(screened):
    with_screen = budget._gemini_daily("每週", screened)
    screened.llm.screen = None
    assert with_screen > budget._gemini_daily("每週", screened) == budget.GEMINI_DAILY["每週"]


def test_primary_takes_over_only_after_days_of_failures(db, screened, monkeypatch):
    primary, screener = provider("codex"), provider("antigravity")
    monkeypatch.setattr(llm, "get_llm", lambda s, role: primary)
    monkeypatch.setattr(llm, "screener", lambda s: screener)
    now = datetime.now(UTC)

    def failed(days, error):
        db.execute(
            "INSERT INTO llm_calls (purpose, provider, model, ok, error, created_at, seconds) "
            "VALUES ('abstract', 'antigravity', 'fake-1', 0, ?, ?, 1)",
            (error, f"{now - timedelta(days=days):%Y-%m-%dT%H:%M:%SZ}"),
        )

    failed(4, "額度剩 0%")
    failed(0, "額度剩 0%")
    assert expert.choose_screener(db, screened) is screener  # 額度用完是排隊
    failed(0, "登入已過期")
    assert expert.choose_screener(db, screened) is primary
    monkeypatch.setattr(llm, "screener", lambda s: (_ for _ in ()).throw(LLMError("沒有安裝")))
    assert expert.choose_screener(db, screened) is primary


def finished_check(db, days, missed):
    stats = {"steps": {"spot_check": {"result": {"checked": 10, "missed": missed}}}}
    db.execute(
        "INSERT INTO runs (kind, status, started_at, stats) VALUES ('daily', 'done', ?, ?)",
        (f"{datetime.now(UTC) - timedelta(days=days):%Y-%m-%dT%H:%M:%SZ}", json.dumps(stats)),
    )


def test_spot_check_finds_missed_papers(db, screened):
    ids = add(db, 14)
    papers = ranking.pipeline.get_papers(db, ids)
    abstract_eval.evaluate_abstracts(db, screened, provider("antigravity", scores(3)), papers[:12])
    abstract_eval.evaluate_abstracts(db, screened, provider("antigravity", scores(10)), papers[12:])
    assert spot_check.due(db, screened)
    result = spot_check.check(db, screened, provider("codex", scores(10)))
    assert (result["checked"], result["missed"], result["gap"]) == (10, 10, 7)
    assert set(result["papers"]) <= set(ids[:12])
    # 分數改以主分析模型為準，下次每日推薦就會考慮。
    assert learning.load_evaluations(db, screened, ids)[result["papers"][0]]["novelty"] == 10


@pytest.mark.parametrize(
    ("past", "due"),
    [
        ([(3, 0)], False),
        ([(8, 1)], True),
        ([(36, 0), (29, 0), (22, 0), (15, 0)], False),
        ([(36, 0), (29, 1), (22, 0), (15, 0)], True),
        ([(50, 0), (43, 0), (36, 0), (29, 0)], True),
    ],
)
def test_spot_check_slows_down_when_nothing_is_missed(db, screened, past, due):
    papers = ranking.pipeline.get_papers(db, add(db, 2))
    abstract_eval.evaluate_abstracts(db, screened, provider("antigravity", scores(3)), papers)
    for days, missed in past:
        finished_check(db, days, missed)
    assert spot_check.due(db, screened) is due
    screened.llm.screen = None
    assert not spot_check.due(db, screened)


def test_screener_uses_its_own_effort(settings, monkeypatch):
    settings.llm.primary, settings.llm.screen = "codex", "antigravity"
    settings.llm.effort = {"abstract": "low", "screen": "high", "expert": "medium"}
    seen = []
    monkeypatch.setattr(llm, "get_llm", lambda s, role: seen.append((role, s.llm.effort)))
    llm.screener(settings)
    settings.llm.screen = None
    llm.screener(settings)
    assert seen[0] == ("screen", settings.llm.effort | {"abstract": "high"})
    assert seen[1] == ("primary", settings.llm.effort)


def test_comparison_corrects_a_constant_difference(db, screened):
    papers = ranking.pipeline.get_papers(db, add(db, 30))
    abstract_eval.evaluate_abstracts(db, screened, provider("codex"), papers)
    known = blindtest.screen_sample(db, screened, 20)
    assert len(known) == 20 and known == blindtest.screen_sample(db, screened, 20)
    calls = provider("antigravity", lambda prompt: judge(prompt, relevance=9))
    result = blindtest.compare_screen(db, screened, calls, known)
    assert result["shift"] == {"relevance": -1.0, "novelty": 0.0, "extension": 0.0}
    assert (result["same_decision"], result["missed"], result["mean_gap"]) == (20, 0, 0.0)
    assert result["correlation"] == 1.0 and providers_of(db) == {"codex": 30}
    calls.reply = LLMError("沒有回應")
    assert blindtest.compare_screen(db, screened, calls, known)["compared"] == 0


@pytest.mark.parametrize("screen", [None, "antigravity"])
def test_results_from_an_accepted_source_are_used_but_it_is_never_called(
    db, settings, screen, no_fulltext
):
    settings.llm.primary, settings.llm.screen = "codex", screen
    settings.llm.accepted, settings.daily.min_quality = ["claude"], 12
    ids = add(db, 30)
    papers = ranking.pipeline.get_papers(db, ids)
    abstract_eval.evaluate_abstracts(db, settings, provider("claude", scores(9)), papers[:20])
    primary, screener = provider("codex", scores(3)), provider("antigravity", scores(3))
    run = ranking.recommend(
        db, settings, primary, depth="deep", limit=5, daily=True,
        screener=screener if screen else None,
    )  # fmt: skip
    assert providers_of(db) == {"claude": 20, screen or "codex": 10}
    chosen = db.all("SELECT paper_id FROM recommendations WHERE run_id = ?", (run,))
    assert len(chosen) == 5 and {row[0] for row in chosen} <= set(ids[:20])
    assert learning.load_evaluations(db, settings, ids)[ids[0]]["novelty"] == 9
    assert backlog.waiting(db, settings.llm.readable) == []


def test_paused_primary_is_never_started_but_recommendations_continue(
    db, settings, monkeypatch, no_fulltext
):
    settings.llm.primary, settings.llm.screen = "codex", None
    settings.llm.accepted, settings.llm.paused = ["claude"], ["codex"]
    settings.daily.min_quality = 12

    def started(*args):
        raise AssertionError("暫停時不能執行")

    monkeypatch.setitem(llm.PROVIDERS, "codex", started)
    ids = add(db, 30)
    papers = ranking.pipeline.get_papers(db, ids)
    abstract_eval.evaluate_abstracts(db, settings, provider("claude", scores(9)), papers[:20])
    primary = llm.get_llm(settings, "primary")
    run = ranking.recommend(db, settings, primary, depth="deep", limit=15, daily=True)
    chosen = db.all("SELECT paper_id FROM recommendations WHERE run_id = ?", (run,))
    assert len(chosen) == 15 and providers_of(db) == {"claude": 20}
    assert llm.build(settings, "codex", "x").model == "x"
    with pytest.raises(QuotaExhausted):
        primary.complete_json("x", {})
    settings.llm.expert = None
    assert status._models(db, settings)[0]["paused"] and status._quota(settings) == []
