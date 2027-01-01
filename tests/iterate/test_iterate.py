from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from autolit import iterate, llm, ranking, sources
from autolit.core import (
    FetchReport,
    LLMError,
    LLMResult,
    Paper,
    QuotaExhausted,
    QuotaUnknown,
    backup,
    open_db,
    ranker_version,
    upsert_paper,
)
from autolit.core.llm import FakeProvider
from autolit.iterate import (
    coverage,
    expert,
    follow_up,
    learning,
    notify,
    proposals,
    status,
    versions,
    weekly,
)
from autolit.llm.quota import QuotaWindow
from autolit.ranking import backlog, embedding, prefilter
from autolit.sources import SourceError, cloud
from autolit.web import library

ABSTRACT = "Our method fails when the retrieved passages contradict each other in long documents."


def add_papers(db, count, start=0):
    return [
        upsert_paper(
            db,
            Paper(
                title=f"Paper number {i}",
                authors=[f"Author{i}"],
                abstract=ABSTRACT,
                arxiv_id=f"2501.{i:05d}",
            ),
            source="arxiv",
            external_id=str(i),
        )[0]
        for i in range(start, start + count)
    ]


def label(db, pid, worth, rater="user"):
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading, rater) VALUES (?, 'weekly', ?, ?)",
        (pid, worth, rater),
    )


def add_evaluation(db, pid, novelty, extension, provider="codex", stage="abstract"):
    result = {"relevance": 8, "novelty": novelty, "extension": extension}
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, ?, ?, 'm', 'v', ?)",
        (pid, stage, provider, json.dumps(result)),
    )


@pytest.fixture
def labelled(db, monkeypatch):
    """50 篇標記，偏好可由向量學會，但模型評分與偏好無關。"""
    ids = add_papers(db, 50)
    rng = np.random.default_rng(0)
    vectors = {}
    for i, pid in enumerate(ids):
        worth = i % 2
        vector = rng.normal(size=16)
        vector[0] += 3 if worth else -3
        vectors[pid] = (vector / np.linalg.norm(vector)).astype(np.float32)
        label(db, pid, worth)
        add_evaluation(db, pid, int(rng.integers(0, 11)), int(rng.integers(0, 11)))
    monkeypatch.setattr(
        ranking, "embed_papers", lambda d, s, i: {p: vectors[p] for p in i}, raising=False
    )
    monkeypatch.setattr(
        ranking,
        "baseline_scores",
        lambda d, s, i: {"bm25": {p: float(rng.random()) for p in i}},
        raising=False,
    )
    return ids


def test_too_few_labels_are_reported_as_insufficient(db, settings):
    for pid in add_papers(db, 6):
        label(db, pid, 1)
    report = iterate.evaluate(db, settings)
    assert not report["sufficient"] and "證據不足" in report["message"]
    assert "標記不足" in versions.advance(db, settings)
    assert ranker_version(db, "candidate") is None


def test_backtest_and_first_candidate(db, settings, labelled):
    report = iterate.evaluate(db, settings)
    assert report["compared_on"] == 50
    assert report["methods"]["preference"]["low"] > 0.8
    assert report["methods"]["current"]["low"] < 0.6
    assert "第 2 版" in versions.advance(db, settings)
    candidate = ranker_version(db, "candidate")
    assert candidate.params.preference and candidate.params.final_preference_weight == 1
    # 回測再好也不會直接切換。
    assert ranker_version(db, "active").id == 1


def test_backtest_ignores_other_models_from_the_blind_test(db, settings):
    pid = add_papers(db, 1)[0]
    add_evaluation(db, pid, 7, 7)
    add_evaluation(db, pid, 1, 1, provider="antigravity")
    assert learning.load_evaluations(db, settings, [pid])[pid]["novelty"] == 7


def test_backtest_does_not_mix_abstract_and_fulltext_scores(db, settings):
    pid = add_papers(db, 1)[0]
    add_evaluation(db, pid, 9, 9)
    add_evaluation(db, pid, 6, 6, stage="deep")
    assert learning.load_evaluations(db, settings, [pid])[pid]["novelty"] == 9


def test_random_labels_do_not_look_learnable(db, settings, labelled):
    rng = np.random.default_rng(1)
    vectors = {p: rng.normal(size=1024).astype(np.float32) for p in labelled}
    labels = {p: i % 2 for i, p in enumerate(labelled)}
    result = learning.auc(learning.out_of_fold(vectors, labels), labels)
    assert result["low"] < 0.5 < result["high"] or result["auc"] < 0.5


def test_expert_labels_are_disclosed_and_give_way_to_the_user(db, settings, labelled):
    db.execute("UPDATE feedback SET rater = 'expert'")
    assert iterate.evaluate(db, settings)["raters"] == {"expert": 50}
    assert "AI 專家" in versions.advance(db, settings)
    first = ranker_version(db, "candidate")
    assert first.params.preference.raters == {"expert": 50}
    # 沒有使用者標記時，線上比較用專家的判斷。
    run = db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('recommend', 'done', ?)",
        (json.dumps({"candidate_version_id": first.id}),),
    ).lastrowid
    db.execute(
        "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh, "
        "ranker_version_id) VALUES (?, ?, 1, 'ranked', 'x', ?)",
        (run, labelled[0], first.id),
    )
    result = iterate.comparison(db, first.id)
    assert (result["comparisons"], result["candidate_wins"]) == (1, 0)
    label(db, labelled[0], 1)  # 使用者有意見時改用使用者的。
    assert iterate.comparison(db, first.id)["candidate_wins"] == 1

    for i, pid in enumerate(labelled):
        label(db, pid, i % 2)
    assert "依你的標記" in versions.advance(db, settings)
    assert ranker_version(db, "candidate").params.preference.raters == {"user": 50}


def play(db, candidate_id, wins, total):
    run = db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('recommend', 'done', ?)",
        (json.dumps({"candidate_version_id": candidate_id}),),
    ).lastrowid
    for i, pid in enumerate(add_papers(db, total, start=1000)):
        owner = candidate_id if i % 2 else 1
        won = i < wins
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh, "
            "ranker_version_id) VALUES (?, ?, ?, 'ranked', 'x', ?)",
            (run, pid, i, owner),
        )
        label(db, pid, int(won == (owner == candidate_id)))


@pytest.mark.parametrize(
    ("wins", "total", "active", "still_comparing"),
    [(39, 60, 2, False), (38, 60, 1, False), (59, 59, 1, True)],
)
def test_switch_needs_sixty_comparisons_and_significance(
    db, settings, wins, total, active, still_comparing
):
    db.execute("INSERT INTO ranker_versions (parent_id, note, status) VALUES (1, 'x', 'candidate')")
    play(db, 2, wins, total)
    assert iterate.comparison(db, 2)["candidate_wins"] == wins
    versions.advance(db, settings)
    assert ranker_version(db, "active").id == active
    assert (ranker_version(db, "candidate") is not None) == still_comparing


def test_old_version_can_be_restored(db):
    db.execute("INSERT INTO ranker_versions (parent_id, note, status) VALUES (1, 'x', 'retired')")
    iterate.activate(db, 2)
    iterate.activate(db, 1)
    assert ranker_version(db, "active").id == 1
    with pytest.raises(ValueError):
        iterate.activate(db, 99)
    assert ranker_version(db, "active").id == 1


def directions(ids, bad_quote=False):
    quote = "this sentence is not in the paper" if bad_quote else ABSTRACT
    support = [{"id": i, "quote": quote, "why": "w"} for i in ids[:3]]
    base = {"gap": "g", "hypothesis": "h", "support": support, "queries": ["passage conflict"]}
    return {"directions": [{"title": t, **base} for t in ("A", "B")]}


def check(index, status):
    found = {"closest": ["P0-1", "made-up"], "objection": "c", "queries": ["second round"]}
    return {"index": index, "status": status, **found}


def verified(prompt, **override):
    ids = [int(i) for i in re.findall(r'"id": (\d+)', prompt)]
    base = {
        "title": "改寫後",
        "gap": "g2",
        "hypothesis": "h2",
        "true_by_definition": False,
        "undecidable": False,
        "status": "partial",
        "support": [
            {"id": i, "level": "indirect" if n else "direct", "why": "w2"}
            for n, i in enumerate(ids)
        ],
        "prior": [{"ref": "P0-1", "difference": "d"}, {"ref": "made-up", "difference": "d"}],
        "counter_evidence": "c",
        "experiment": "e",
        "resources": "r",
        "risks": "k",
    }
    return base | override


@pytest.fixture
def research(db, monkeypatch):
    """三篇有標記的論文，以及假的檢索、向量與全文。"""
    ids = add_papers(db, 3)
    for pid in ids:
        label(db, pid, 1)
    state = {"ids": ids, "queries": [], "verify": {}, "prompts": []}
    hit = Paper(title="Existing work", arxiv_id="2401.00009", landing_url="https://arxiv.org/x")

    def arxiv(http, words):
        state["queries"].append(" ".join(words))
        if state.get("offline"):
            raise SourceError("連線逾時")
        return [hit]

    def reply(prompt):
        if "hypothesis：可以被實驗推翻的一句假設。\n- support：至少" in prompt:
            return directions(ids)
        if "objection：" in prompt:
            return {"checks": [check(0, "not_found"), check(1, "solved")]}
        state["prompts"].append(prompt)
        return verified(prompt, **state["verify"])

    def citing(http, paper):
        if state.get("offline"):
            raise SourceError("連線逾時")
        return [Paper(title=f"Follow-up of {paper.title}", abstract="a")]

    monkeypatch.setattr(proposals, "_arxiv", arxiv)
    monkeypatch.setattr(proposals, "_citing", citing)
    monkeypatch.setattr(proposals.embedding, "embed", lambda s, texts: np.ones((len(texts), 4)))
    monkeypatch.setattr(proposals.embedding, "paper_vectors", lambda *a: {})
    monkeypatch.setattr(sources.fulltext, "read", lambda http, s, urls, paper: "FULL " * 200)
    db.execute("DELETE FROM embeddings")
    state["model"] = FakeProvider(reply)
    return state


def test_proposals_are_rewritten_after_reading_and_checked_twice(db, settings, research):
    created = iterate.propose_directions(db, settings, research["model"])
    assert len(created) == 1  # 已有解法的方向不再花額度讀全文。
    assert len(research["prompts"]) == 1 and '"excerpt"' in research["prompts"][0]
    row = db.one("SELECT * FROM proposals")
    body = json.loads(row["body"])
    title = db.one("SELECT title FROM papers WHERE id = ?", (research["ids"][0],))[0]
    assert row["status"] == "pending" and body["basis"] == "feedback"
    assert (row["title"], body["hypothesis"]) == ("改寫後", "h2")
    assert [p["title"] for p in body["prior"]] == [f"Follow-up of {title}"]
    assert (
        body["prior"][0]["fulltext"] and [s["level"] for s in body["support"]].count("direct") == 1
    )
    assert body["search"]["scope"] == "本機資料庫與 arXiv，以及部分引用相關論文的後續研究"
    assert "Existing work" in research["prompts"][0]
    assert "second round" in research["queries"] and "second round" in body["search"]["queries"]


@pytest.mark.parametrize(
    "flaw",
    [
        {"true_by_definition": True},
        {"undecidable": True},
        {"status": "solved"},
        {"support": []},
    ],
)
def test_unsound_proposals_are_not_shown(db, settings, research, flaw):
    research["verify"] = flaw
    with pytest.raises(LLMError, match="無法成立"):
        iterate.propose_directions(db, settings, research["model"])
    assert db.one("SELECT count(*) FROM proposals")[0] == 0


def test_indirect_support_alone_is_not_enough(db, settings, research):
    weak = [{"id": i, "level": "indirect", "why": "w"} for i in research["ids"]]
    research["verify"] = {"support": weak}
    with pytest.raises(LLMError, match="無法成立"):
        iterate.propose_directions(db, settings, research["model"])


def test_one_failed_check_does_not_stop_the_others(db, settings, research, monkeypatch):
    both = {"checks": [check(0, "not_found"), check(1, "partial")]}
    real, calls = proposals.complete_and_log, []

    def call(db, llm, prompt, schema, *, purpose, papers=()):
        if purpose == "propose_check":
            return LLMResult(data=both, provider="x", model="x", seconds=0)
        if purpose == "propose_verify":
            calls.append(purpose)
            if len(calls) == 1:
                raise LLMError("模型逾時")
        return real(db, llm, prompt, schema, purpose=purpose)

    monkeypatch.setattr(proposals, "complete_and_log", call)
    assert len(iterate.propose_directions(db, settings, research["model"])) == 1


def test_failed_searches_are_retried_and_disclosed(db, settings, research):
    research["offline"] = True
    iterate.propose_directions(db, settings, research["model"])
    assert research["queries"].count("passage conflict") == 3  # 兩個方向各一次，加上補查。
    body = json.loads(db.one("SELECT body FROM proposals")[0])
    assert "只有本機資料庫" in body["search"]["scope"]
    assert "查不到引用紀錄" in body["search"]["scope"]


def test_earlier_directions_are_given_to_the_model(db, settings, research):
    db.execute("INSERT INTO proposals (title, body, status) VALUES ('舊方向', '{}', 'rejected')")
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        raise LLMError("停")

    with pytest.raises(LLMError):
        iterate.propose_directions(db, settings, FakeProvider(reply))
    assert "舊方向" in prompts[0]


def test_outline_covers_every_section():
    text = "Intro text. " * 900
    for title in ("3 Method", "5 Analysis", "5.3 Effect of History", "6 Limitations"):
        text += f"\n{title}\nSTART {title} " + "word " * 1500
    text += "\nA Prompts\n" + "prompt " * 1500
    short = proposals.outline(text)
    assert len(short) < 13_000
    assert all(
        f"START {t}" in short for t in ("3 Method", "5.3 Effect of History", "6 Limitations")
    )
    assert short.count("prompt ") < short.count("word ") / 5


def test_proposals_without_real_quotes_are_rejected(db, settings):
    ids = add_papers(db, 3)
    for pid in ids:
        label(db, pid, 1)
    with pytest.raises(LLMError, match="依據"):
        iterate.propose_directions(db, settings, FakeProvider(directions(ids, bad_quote=True)))
    assert db.one("SELECT count(*) FROM proposals")[0] == 0


@pytest.fixture
def flow(monkeypatch):
    calls = {"fetch": 0, "recommend": 0, "fail": True, "cloud_errors": {}}

    def fetch(db, settings, *, sources):
        calls["fetch"] += 1
        calls["sources"] = sources
        add_papers(db, 3)
        return FetchReport(fetched=3)

    def recommend(db, settings, model, *, depth, limit, daily):
        calls["limit"] = limit
        calls["recommend"] += 1
        if calls["fail"]:
            raise LLMError("額度用完")
        return db.execute(
            "INSERT INTO runs (kind, depth, status) VALUES ('recommend', 'deep', 'done')"
        ).lastrowid

    monkeypatch.setattr(sources, "fetch", fetch)
    monkeypatch.setattr(
        cloud, "fetch_cloud", lambda *a: FetchReport(errors=dict(calls["cloud_errors"]))
    )
    monkeypatch.setattr(sources, "enrich", lambda *a: 0)
    monkeypatch.setattr(sources, "recheck_withdrawn", lambda *a: None)
    monkeypatch.setattr(coverage, "check", lambda db, settings, since, until: {"added": 0})
    monkeypatch.setattr(ranking, "recommend", recommend)
    monkeypatch.setattr(llm, "get_llm", lambda *a: FakeProvider({}))
    return calls


def test_weekly_resumes_after_failure(settings, flow):
    with pytest.raises(LLMError):
        iterate.run_weekly(settings)
    flow["fail"] = False
    run_id = iterate.run_weekly(settings)
    assert (flow["fetch"], flow["recommend"]) == (1, 2)
    with open_db(settings) as db:
        rows = db.all("SELECT status, stats FROM runs WHERE kind = 'weekly'")
        assert [r["status"] for r in rows] == ["done"]
        steps = json.loads(rows[0]["stats"])["steps"]
        assert steps["recommend"]["result"] == run_id
        # 沒有足夠論文可提案時留下原因，但不影響每週推薦。
        assert "error" in steps["proposals"]
        assert not iterate.due(db, settings)


def test_daily_runs_once_a_day_and_keeps_heavy_work_rare(settings, flow):
    flow["fail"] = False
    iterate.run_weekly(settings, "daily")
    assert flow["limit"] == settings.daily.recommend
    # 雲端正常時，電腦只抓雲端沒有的來源。
    assert set(flow["sources"]) == set(sources.SOURCES) - {"arxiv", "openalex"}
    with open_db(settings) as db:
        assert not iterate.due(db, settings, "daily")
        assert iterate.due(db, settings, "weekly")
        db.execute("UPDATE runs SET started_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 day')")
        assert iterate.due(db, settings, "daily")
        # 每週模式滿七個日期才到期，不會因為多次檢查而提早。
        db.execute("INSERT INTO runs (kind, status) VALUES ('weekly', 'done')")
        for days, expected in ((6, False), (7, True)):
            ago = f"-{days} days"
            db.execute(
                "UPDATE runs SET started_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) "
                "WHERE kind = 'weekly'",
                (ago,),
            )
            assert iterate.due(db, settings, "weekly") is expected
        db.execute("DELETE FROM runs WHERE kind = 'weekly'")
    flow["cloud_errors"] = {"arxiv": "雲端還沒有這個來源的結果"}
    iterate.run_weekly(settings, "daily")
    # 隔天只補抓雲端缺少的 arXiv，失敗過的研究提案也不會天天重試。
    assert flow["sources"] == ["arxiv"]
    with open_db(settings) as db:
        rows = db.all("SELECT stats FROM runs WHERE kind = 'daily' ORDER BY id")
        assert ["proposals" in json.loads(r["stats"])["steps"] for r in rows] == [True, False]


def test_daily_day_starts_at_five_and_failures_wait_an_hour(db, settings):
    def at(day, hour):
        return datetime(2026, 12, day, hour).astimezone()

    def run(when, status):
        text = f"{when.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"
        db.execute(
            "INSERT INTO runs (kind, status, started_at, finished_at) VALUES ('daily', ?, ?, ?)",
            (status, text, text),
        )

    run(at(28, 9), "done")
    assert not iterate.due(db, settings, "daily", now=at(28, 23))
    assert not iterate.due(db, settings, "daily", now=at(29, 3))
    assert iterate.due(db, settings, "daily", now=at(29, 5))
    run(at(29, 8), "failed")
    assert not iterate.due(db, settings, "daily", now=at(29, 8) + timedelta(minutes=30))
    assert iterate.due(db, settings, "daily", now=at(29, 9))


def test_waits_for_network_and_ollama_after_boot(settings, monkeypatch):
    up = {"github.com": 3, "127.0.0.1": 5}  # 第幾次檢查後才連得上
    waited = []
    monkeypatch.setattr(weekly, "_reachable", lambda host, port: len(waited) >= up.get(host, 5))
    assert iterate.ready(settings, sleep=waited.append) and len(waited) == 5
    # 一直沒有網路就等下次；只有 Ollama 沒開則照常執行，留下看得到的錯誤。
    monkeypatch.setattr(weekly, "_reachable", lambda host, port: False)
    assert not iterate.ready(settings, sleep=waited.append)
    monkeypatch.setattr(weekly, "_reachable", lambda host, port: port == 443)
    assert iterate.ready(settings, sleep=waited.append)


def test_interruption_after_saving_does_not_make_a_second_list(settings, flow):
    flow["fail"] = False
    first = iterate.run_weekly(settings)
    with open_db(settings) as db:
        # 推薦已存檔，但步驟還沒記錄就中斷。
        db.execute(
            "UPDATE runs SET status = 'failed', stats = json_remove(stats, '$.steps.recommend') "
            "WHERE kind = 'weekly'"
        )
    assert iterate.run_weekly(settings) == first
    assert flow["recommend"] == 1


def test_only_one_weekly_run_at_a_time(settings):
    with (
        iterate.exclusive(settings),
        pytest.raises(iterate.AlreadyRunning),
        iterate.exclusive(settings),
    ):
        pass


def test_labels_trigger_new_proposals_before_a_month(db):
    assert weekly._proposal_due(db)
    db.execute(
        "INSERT INTO proposals (title, body) VALUES ('t', '{\"basis\": \"recommendations\"}')"
    )
    assert not weekly._proposal_due(db)
    ids = add_papers(db, 3)
    for pid in ids:
        label(db, pid, 1, "expert")
    assert weekly._proposal_due(db)
    db.execute("INSERT INTO proposals (title, body) VALUES ('t', '{\"basis\": \"expert\"}')")
    assert not weekly._proposal_due(db)
    for pid in ids:
        label(db, pid, 1)
    assert weekly._proposal_due(db)
    db.execute("INSERT INTO proposals (title, body) VALUES ('t', '{\"basis\": \"feedback\"}')")
    assert not weekly._proposal_due(db)


def test_repeated_failures_stop_for_the_day_but_quota_does_not(settings, flow, monkeypatch):
    def later(db):
        db.execute("UPDATE runs SET finished_at = '2020-01-01T00:00:00Z'")

    for _ in range(3):
        with open_db(settings) as db:
            assert iterate.due(db, settings, "daily")
        with pytest.raises(LLMError):
            iterate.run_weekly(settings, "daily")
        with open_db(settings) as db:
            later(db)
    with open_db(settings) as db:
        assert not iterate.due(db, settings, "daily")
        assert iterate.due(db, settings, "daily", now=datetime.now(UTC) + timedelta(days=1))
        db.execute("DELETE FROM runs")

    def no_quota(*args, **kwargs):
        raise QuotaExhausted("額度用完")

    monkeypatch.setattr(ranking, "recommend", no_quota)
    for _ in range(4):
        with pytest.raises(QuotaExhausted):
            iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        later(db)
        assert iterate.due(db, settings, "daily")


def expert_reply(prompt):
    papers = json.loads(prompt[prompt.rindex("\n[") :])
    return {
        "papers": [
            {
                "id": p["id"],
                "on_topic": p["id"] % 5 != 0,
                "novelty": 2,
                "extension": p["id"] % 2,
                "reason_zh": "理由\n說明",
            }
            for p in papers
        ]
    }


def test_expert_judges_new_recommendations_without_the_user(db, settings):
    ids = add_papers(db, 24)
    run = db.execute("INSERT INTO runs (kind, status) VALUES ('recommend', 'done')").lastrowid
    for i, pid in enumerate(ids[:12]):
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
            "VALUES (?, ?, ?, 'ranked', '系統理由')",
            (run, pid, i + 1),
        )
    for pid in ids:
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept) "
            "VALUES (?, ?, 'abstract', 0.9, 1)",
            (run, pid),
        )
    settings.llm.primary = "codex"
    for pid in ids[12:]:
        add_evaluation(db, pid, 4, 4)
    model = FakeProvider(expert_reply)
    result = iterate.judge_new(db, settings, model, run)
    # 推薦的全部判斷，另有兩篇對照；提示中看不到系統的理由與分數。
    assert result["judged"] == result["asked"] == 14 and len(model.prompts) == 2
    assert all("系統理由" not in p and "0.9" not in p for p in model.prompts)
    rows = db.all("SELECT * FROM feedback WHERE rater = 'expert' AND context = 'weekly'")
    assert {r["paper_id"] for r in rows} >= set(ids[:12])
    for r in rows:
        assert r["worth_reading"] == int(r["paper_id"] % 5 != 0 and r["paper_id"] % 2 == 1)
        assert r["reason"] == "理由 說明"
    # 判斷過的推薦不再重複消耗額度。
    again = FakeProvider(expert_reply)
    iterate.judge_new(db, settings, again, run)
    asked = {p["id"] for x in again.prompts for p in json.loads(x[x.rindex("\n[") :])}
    assert asked.isdisjoint(ids[:12])


def test_expert_failure_does_not_lose_the_recommendations(settings, flow, monkeypatch):
    flow["fail"] = False

    def broken(*args):
        raise QuotaExhausted("Gemini 額度用完")

    monkeypatch.setattr(expert, "judge_new", broken)
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        row = db.one("SELECT status, stats FROM runs WHERE kind = 'daily'")
        assert row["status"] == "done"
        assert "額度用完" in json.loads(row["stats"])["steps"]["expert"]["error"]


def saved_status(settings):
    with open_db(settings) as db:
        row = db.one("SELECT stats FROM runs WHERE kind = 'daily' ORDER BY id DESC LIMIT 1")
        return json.loads(row["stats"])["status"]


def test_status_tells_what_worked_and_what_did_not(settings, flow, monkeypatch):
    flow["fail"] = False
    fetched = FetchReport(
        by_source={"jmlr": 1, "acl:acl-2026": 2},
        errors={
            "acl:emnlp-2026": "raw.githubusercontent.com 沒有這份資料（404）：x",
            "eccv": "api.crossref.org 連線失敗：逾時",
        },
    )
    monkeypatch.setattr(sources, "fetch", lambda *a, **k: fetched)
    monkeypatch.setattr(
        expert, "judge_new", lambda *a: {"judged": 1, "worth_reading": 1, "asked": 3}
    )
    recommend = ranking.recommend

    def with_stats(db, *args, **kwargs):
        run = recommend(db, *args, **kwargs)
        db.execute("""UPDATE runs SET stats = '{"recommended": 0}' WHERE id = ?""", (run,))
        return run

    monkeypatch.setattr(ranking, "recommend", with_stats)
    iterate.run_weekly(settings, "daily")
    status = saved_status(settings)
    states = {name: item["state"] for name, item in status["sources"].items()}
    assert states["acl:emnlp-2026"] == "not_published" and states["eccv"] == "failed"
    assert states["jmlr"] == states["arxiv"] == "ok" and states["openalex"] == "ok"
    steps = {name: (item["state"], item["code"]) for name, item in status["steps"].items()}
    assert steps["fetch"] == ("partial", "network")
    assert steps["recommend"] == ("ok", None)
    assert "review" not in steps
    assert steps["expert"] == ("partial", "model")
    assert steps["proposals"] == ("failed", "model")
    assert status["backlog"] == {
        "remaining": 0, "evaluated": 0, "limit": 0, "code": None, "days_left": 0, "finish_on": None,
    }  # fmt: skip
    assert [m["fallback"] for m in status["models"]] == [False, True]


def test_unpublished_list_stays_marked_between_weekly_fetches(settings, flow, monkeypatch):
    flow["fail"] = False
    missing = {"acl:emnlp-2026": "raw.githubusercontent.com 沒有這份資料（404）：x"}
    monkeypatch.setattr(sources, "fetch", lambda *a, **k: FetchReport(errors=missing))
    iterate.run_weekly(settings, "daily")
    # 之後兩天都沒輪到抓會議名單。
    monkeypatch.setattr(sources, "fetch", lambda *a, **k: FetchReport())
    for _ in range(2):
        iterate.run_weekly(settings, "daily")
        found = saved_status(settings)["sources"]
        assert found["acl:emnlp-2026"]["state"] == "not_published"
        assert found["acl:acl-2026"]["state"] == "not_due"
    # 其間抓到名單後，不再沿用舊結果。
    sources._State(settings).mark("acl:emnlp-2026", date.today())
    iterate.run_weekly(settings, "daily")
    assert saved_status(settings)["sources"]["acl:emnlp-2026"]["state"] == "not_due"


def test_arxiv_outage_only_makes_enrich_partial(settings, flow, monkeypatch):
    def down(*args):
        raise sources.SourceError("export.arxiv.org 連線失敗：HTTP 429")

    flow["fail"] = False
    done = []
    monkeypatch.setattr(sources, "enrich", lambda *a: done.append(1) or 0)
    monkeypatch.setattr(sources, "recheck_withdrawn", down)
    iterate.run_weekly(settings, "daily")
    step = saved_status(settings)["steps"]["enrich"]
    assert done and (step["state"], step["code"]) == ("partial", "network")
    assert "429" in step["message"]
    # 舊紀錄的結果是整數，照樣讀得到。
    old = status._steps(settings, {"enrich": {"result": 3}}, finished=True)
    assert old["enrich"]["state"] == "ok"
    monkeypatch.setattr(sources, "enrich", down)
    iterate.run_weekly(settings, "daily")
    assert saved_status(settings)["steps"]["enrich"]["state"] == "failed"


def test_status_is_written_when_the_run_fails(settings, flow, monkeypatch):
    def unknown(*args, **kwargs):
        raise QuotaUnknown("無法確認訂閱額度")

    monkeypatch.setattr(ranking, "recommend", unknown)
    with pytest.raises(QuotaExhausted):
        iterate.run_weekly(settings, "daily")
    steps = saved_status(settings)["steps"]
    assert steps["recommend"]["code"] == "quota_unknown"
    assert steps["expert"]["state"] == steps["proposals"]["state"] == "pending"


def test_unpublished_lists_do_not_cause_daily_refetching(settings, flow, monkeypatch):
    flow["fail"] = False
    errors = {"paperlists:nips2027": "githubusercontent.com 沒有這份資料（404）：x"}
    calls = []

    def fetch(db, settings, *, sources):
        calls.append(sources)
        return FetchReport(errors=errors)

    monkeypatch.setattr(sources, "fetch", fetch)
    for expected in (1, 1):
        iterate.run_weekly(settings, "daily")
        assert len(calls) == expected
    with open_db(settings) as db:
        db.execute("DELETE FROM runs")
    errors["eccv"] = "連線失敗"
    for expected in (2, 3):
        iterate.run_weekly(settings, "daily")
        assert len(calls) == expected


def test_backup_runs_after_the_day_is_done_and_failure_is_only_noted(settings, flow, monkeypatch):
    flow["fail"] = False
    iterate.run_weekly(settings, "daily")
    saved = backup.available(settings.db_path)
    assert {b.kind for b in saved} == {"daily", "weekly"}
    with sqlite3.connect(saved[0].path) as copy:
        assert copy.execute("SELECT status FROM runs WHERE kind = 'daily'").fetchone()[0] == "done"
    copy.close()
    assert saved_status(settings)["steps"]["backup"]["state"] == "ok"

    def full(*args, **kwargs):
        raise backup.BackupError("備份失敗：磁碟空間不足")

    monkeypatch.setattr(backup, "daily", full)
    iterate.run_weekly(settings, "daily")
    status = saved_status(settings)
    assert status["steps"]["backup"] == {
        "state": "failed", "code": "storage", "message": "備份失敗：磁碟空間不足",
    }  # fmt: skip
    with open_db(settings) as db:
        assert not iterate.due(db, settings, "daily")


def test_saving_for_later_is_not_a_judgement(db, settings):
    pid = add_papers(db, 1)[0]
    db.execute(
        "INSERT INTO feedback (paper_id, context, reading_state) VALUES (?, 'weekly', 'later')",
        (pid,),
    )
    assert pid not in learning.load_labels(db)
    assert pid not in prefilter.candidate_pool(db, settings)
    label(db, pid, 1, "expert")
    assert learning.load_labels(db) == {pid: 1}


def test_ollama_problems_have_their_own_code(settings, monkeypatch):
    settings.embedding.base_url = "http://127.0.0.1:1"
    with pytest.raises(embedding.EmbeddingError) as error:
        embedding.embed(settings, ["text"])
    assert status.reason_code(error.value) == "ollama"


@pytest.fixture
def toasts(monkeypatch):
    shown = []
    monkeypatch.setattr(notify, "show", lambda *message: shown.append(message))
    return shown


def test_one_notification_a_day_even_with_retries(settings, flow, toasts):
    flow["fail"] = False
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        run = db.one("SELECT max(id) FROM runs WHERE kind = 'recommend'")[0]
        for i, pid in enumerate(add_papers(db, 3, start=50)):
            db.execute(
                "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
                "VALUES (?, ?, ?, 'ranked', 'x')",
                (run, pid, i),
            )
            label(db, pid, int(i < 2), "expert")
        assert notify.after_run(db, settings, "daily")
        assert not notify.after_run(db, settings, "daily")
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert not notify.after_run(db, settings, "daily")
        tomorrow = datetime.now(UTC) + timedelta(days=1)
        assert notify.after_run(db, settings, "daily", now=tomorrow)
    assert len(toasts) == 2
    assert "3 篇" in toasts[0][0] and "2 篇值得讀" in toasts[0][1]
    assert "沒有達到推薦門檻" in toasts[1][0]


def test_failures_are_announced_only_when_waiting_does_not_help(settings, flow, toasts):
    for attempt in range(3):
        with pytest.raises(LLMError):
            iterate.run_weekly(settings, "daily")
        with open_db(settings) as db:
            assert notify.after_run(db, settings, "daily") is (attempt == 2)
    assert len(toasts) == 1 and "明天會再執行" in toasts[0][1]
    # 同一天稍後成功也不再通知。
    flow["fail"] = False
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert not notify.after_run(db, settings, "daily")


def test_long_quota_wait_is_announced(settings, flow, toasts, monkeypatch):
    def no_quota(*args, **kwargs):
        raise QuotaExhausted("額度用完")

    monkeypatch.setattr(ranking, "recommend", no_quota)
    with pytest.raises(QuotaExhausted):
        iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert not notify.after_run(db, settings, "daily")
        ago = f"{datetime.now(UTC) - timedelta(hours=4):%Y-%m-%dT%H:%M:%SZ}"
        db.execute("UPDATE runs SET started_at = ? WHERE kind = 'daily'", (ago,))
        assert notify.after_run(db, settings, "daily")
    assert "額度" in toasts[0][1] and "自動再試" in toasts[0][1]


def test_notification_problem_is_recorded(settings, flow, monkeypatch):
    flow["fail"] = False

    def closed(*message):
        raise RuntimeError("Windows 的通知已關閉")

    monkeypatch.setattr(notify, "show", closed)
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert not notify.after_run(db, settings, "daily")
    step = saved_status(settings)["steps"]["notify"]
    assert step["state"] == "failed" and "已關閉" in step["message"]


def test_recommendations_do_not_depend_on_the_learned_preference(settings, flow, monkeypatch):
    flow["fail"] = False

    def broken(*args):
        raise ValueError("無法學習")

    monkeypatch.setattr(learning, "taste", broken)
    monkeypatch.setattr(backlog, "waiting", lambda *a: [1])
    given = []
    monkeypatch.setattr(
        backlog,
        "evaluate",
        lambda db, settings, model, taste: given.append(taste) or {"evaluated": 1, "code": None},
    )
    iterate.run_weekly(settings, "daily")
    # 偏好學不出來時，推薦與舊論文都照常進行。
    steps = saved_status(settings)["steps"]
    assert steps["recommend"]["state"] == steps["backlog"]["state"] == "ok" and given == [None]


def test_next_notification_gives_the_real_reason(settings, flow, toasts, monkeypatch):
    def no_quota(*args, **kwargs):
        raise QuotaExhausted("額度用完")

    def closed(*message):
        raise notify.NotificationsOff("Windows 的通知已關閉")

    monkeypatch.setattr(ranking, "recommend", no_quota)
    with pytest.raises(QuotaExhausted):
        iterate.run_weekly(settings, "daily")
    later = datetime.now(UTC) + timedelta(hours=4)
    with open_db(settings) as db:
        with monkeypatch.context() as patch:
            patch.setattr(notify, "show", closed)
            assert not notify.after_run(db, settings, "daily", now=later)
        assert saved_status(settings)["steps"]["notify"]["code"] == "notifications_off"
        assert notify.after_run(db, settings, "daily", now=later)
        assert "額度" in toasts[0][1]


def add_proposal(db, ids, status="adopted"):
    body = {
        "basis": "expert",
        "gap": "g",
        "hypothesis": "h",
        "support": [
            {"paper_id": i, "title": f"T{i}", "quote": ABSTRACT, "why": "w"} for i in ids[:3]
        ],
        "prior": [],
        "search": {"date": "2026-12-01", "queries": ["passage conflict"], "found": 1, "scope": "s"},
    }
    return db.execute(
        "INSERT INTO proposals (title, body, status, user_note) VALUES ('原題目', ?, ?, 'n')",
        (json.dumps(body), status),
    ).lastrowid


def matcher(relation="partial", quote=ABSTRACT):
    def reply(prompt):
        data = json.loads(prompt[prompt.rindex('\n[{"direction"') :])
        return {
            "matches": [
                {
                    "direction": d["direction"],
                    "paper": p["paper"],
                    "relation": relation,
                    "why_zh": "w",
                    "quote": quote,
                }
                for d in data
                for p in d["papers"]
            ]
        }

    return FakeProvider(reply)


def test_new_papers_are_compared_with_kept_directions_once(db, settings, monkeypatch):
    ids = add_papers(db, 300)
    kept, rejected = add_proposal(db, ids), add_proposal(db, ids, "rejected")
    vectors = {pid: np.array([pid / 1000, 0.0], dtype=np.float32) for pid in ids}
    monkeypatch.setattr(embedding, "paper_vectors", lambda db, s, wanted: vectors)
    monkeypatch.setattr(embedding, "embed", lambda s, texts: np.array([[1.0, 0.0]]))
    # 引句對不上的不存檔，之後會重新判定。
    assert follow_up.track(db, settings, matcher(quote="this is not in the paper"))["compared"] == 0
    model = matcher()
    counts = follow_up.track(db, settings, model)
    assert len(model.prompts) == 1 and counts == {"compared": 3, "partial": 3}
    rows = db.all("SELECT * FROM proposal_matches")
    # 只比對最接近的 1%，不含沒保留的方向。
    assert {r["paper_id"] for r in rows} == set(ids[-3:])
    assert {r["proposal_id"] for r in rows} == {kept} and rejected != kept
    assert follow_up.track(db, settings, model) == {"compared": 0} and len(model.prompts) == 1


def test_follow_up_runs_daily_and_is_announced(settings, flow, toasts, monkeypatch):
    flow["fail"] = False
    monkeypatch.setattr(
        follow_up, "track", lambda *a: {"compared": 5, "partial": 1, "solves": 1, "related": 3}
    )
    iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert saved_status(settings)["steps"]["follow_up"]["state"] == "skipped"
        add_proposal(db, add_papers(db, 3), "kept")
    iterate.run_weekly(settings, "daily")
    assert saved_status(settings)["steps"]["follow_up"]["state"] == "ok"
    with open_db(settings) as db:
        assert notify.after_run(db, settings, "daily")
    assert "2 篇論文和你保留的研究方向重疊" in toasts[0][1]


def test_recheck_rewrites_and_keeps_the_old_version(db, settings, research):
    pid = add_proposal(db, research["ids"])
    near = add_papers(db, 1, start=70)[0]
    db.execute(
        "INSERT INTO proposal_matches (proposal_id, paper_id, relation, why_zh, quote, similarity, "
        "model) VALUES (?, ?, 'partial', 'w', 'q', 0.7, 'm')",
        (pid, near),
    )
    result = proposals.recheck(db, settings, research["model"], pid)
    row = db.one("SELECT * FROM proposals WHERE id = ?", (pid,))
    body = json.loads(row["body"])
    assert result["result"] == "revised" and body["recheck"] == result
    assert result["compared"] == ["Paper number 70"]
    assert "Paper number 70" in research["prompts"][-1]
    # 使用者的決定與備註不變。
    assert (row["title"], row["status"], row["user_note"]) == ("改寫後", "adopted", "n")
    old = db.one("SELECT * FROM proposal_revisions")
    assert old["title"] == "原題目" and json.loads(old["body"])["gap"] == "g"


def test_failed_recheck_only_leaves_a_note(db, settings, research):
    pid = add_proposal(db, research["ids"])
    research["verify"] = {"status": "solved"}
    result = proposals.recheck(db, settings, research["model"], pid)
    row = db.one("SELECT * FROM proposals WHERE id = ?", (pid,))
    body = json.loads(row["body"])
    assert result["result"] == "unsound" and "直接解法" in body["recheck"]["note"]
    assert (row["title"], row["status"], body["gap"]) == ("原題目", "adopted", "g")
    assert db.one("SELECT count(*) FROM proposal_revisions")[0] == 0


def test_internal_numbers_are_replaced_by_paper_names(db, settings, research):
    research["verify"] = {
        "gap": "相近研究 P0-1 已觀察到，需要 0-1 週，P9-9 與 2026-12-01 不變",
        "risks": "P0-1",
    }
    iterate.propose_directions(db, settings, research["model"])
    body = json.loads(db.one("SELECT body FROM proposals")[0])
    assert (
        body["gap"]
        == "相近研究《Follow-up of Paper number 0》已觀察到，需要 0-1 週，P9-9 與 2026-12-01 不變"
    )
    assert body["risks"] == "《Follow-up of Paper number 0》"


def test_solved_direction_is_rechecked_once_a_week(settings, flow, monkeypatch):
    flow["fail"] = False
    monkeypatch.setattr(follow_up, "track", lambda *a: {"compared": 0})
    calls = []

    def recheck(db, settings, model, proposal_id):
        calls.append(proposal_id)
        title = db.one(
            "SELECT p.title FROM proposal_matches m JOIN papers p ON p.id = m.paper_id "
            "ORDER BY m.rowid DESC LIMIT 1"
        )[0]
        result = {"result": "unsound", "compared": [title]}
        db.execute(
            "UPDATE proposals SET body = json_set(body, '$.recheck', json(?))",
            (json.dumps(result),),
        )
        return result

    def solved_by(db, paper):
        db.execute(
            "INSERT INTO proposal_matches (proposal_id, paper_id, relation, why_zh, quote, "
            "similarity, model) VALUES (1, ?, 'solves', 'w', 'q', 0.7, 'm')",
            (paper,),
        )

    monkeypatch.setattr(proposals, "recheck", recheck)
    model = FakeProvider({})
    model.quota = lambda: [QuotaWindow(name="ChatGPT 5 小時", remaining=0.2)]
    monkeypatch.setattr(llm, "get_llm", lambda *a: model)
    with open_db(settings) as db:
        ids = add_papers(db, 6)
        add_proposal(db, ids)
        solved_by(db, ids[4])
    iterate.run_weekly(settings, "daily")
    assert not calls  # 額度不足
    model.quota = lambda: [QuotaWindow(name="ChatGPT 5 小時", remaining=0.9)]
    iterate.run_weekly(settings, "daily")
    iterate.run_weekly(settings, "daily")
    assert calls == [1]
    with open_db(settings) as db:
        solved_by(db, ids[5])
    iterate.run_weekly(settings, "daily")
    assert calls == [1]  # 一週內不再重查
    with open_db(settings) as db:
        db.execute("UPDATE runs SET started_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-8 days')")
    iterate.run_weekly(settings, "daily")
    assert calls == [1, 1]


def _noted_backlog(settings):
    lines = "".join(
        path.read_text(encoding="utf-8")
        for path in (settings.data_dir / "activity").glob("*/events.jsonl")
    ).splitlines()
    return [e["state"] for e in map(json.loads, filter(None, lines)) if e.get("name") == "backlog"]


def test_backlog_continues_in_batches_during_the_day(settings, flow, monkeypatch):
    flow["fail"] = False
    monkeypatch.setattr(weekly, "ready", lambda settings: True)
    monkeypatch.setattr(settings.backlog, "daily", 30)
    counts = iter([10, 10, 10, 10])
    left = {"done": 0}

    def evaluate(db, settings, model, taste):
        count = next(counts)
        left["done"] += count
        return {"evaluated": count, "code": None}

    monkeypatch.setattr(backlog, "evaluate", evaluate)
    monkeypatch.setattr(backlog, "evaluated_on", lambda *a: left["done"])
    monkeypatch.setattr(backlog, "waiting", lambda *a: [1] * (100 - left["done"]))
    now = datetime.now(UTC)
    assert iterate.continue_backlog(settings, now=now) is None  # 今天還沒推薦
    iterate.run_weekly(settings, "daily")
    assert left["done"] == 10
    got = [
        iterate.continue_backlog(settings, now=now + timedelta(minutes=m))
        for m in (5, 60, 70, 125, 200)
    ]
    assert got == [None, 10, None, 10, None]
    assert saved_status(settings)["steps"]["backlog"]["state"] == "ok"
    # 只有真的開始評估的三次會留下執行紀錄，沒事做的檢查不記。
    assert _noted_backlog(settings) == ["start", "end"] * 3


def test_picks_are_judged_after_the_abstracts_are_done(settings, flow, monkeypatch):
    flow["fail"] = False
    monkeypatch.setattr(weekly, "ready", lambda settings: True)
    monkeypatch.setattr(backlog, "waiting", lambda *a: [])
    left, windows = list(range(40)), []
    model = FakeProvider({})
    model.quota = lambda: windows
    monkeypatch.setattr(expert, "choose", lambda *a, **k: model)
    monkeypatch.setattr(expert, "picks_today", lambda *a: left)
    monkeypatch.setattr(backlog, "to_judge", lambda *a: left)

    def judge(*args, **kwargs):
        left.clear()
        return {"judged": 40}

    iterate.run_weekly(settings, "daily")
    monkeypatch.setattr(expert, "judge_backlog", judge)
    now = datetime.now(UTC) + timedelta(hours=1)
    left[:] = range(40)
    windows[:] = [QuotaWindow(name="Gemini 每週", remaining=0.0, stop=0.0)]
    assert iterate.continue_backlog(settings, now=now) is None and len(left) == 40  # 等額度重置
    windows[:] = [QuotaWindow(name="Gemini 每週", remaining=0.5, stop=0.0)]
    with open_db(settings) as db:
        db.execute("DELETE FROM llm_calls")
        db.execute(
            "INSERT INTO llm_calls (provider, purpose, ok, seconds, created_at) "
            "VALUES ('antigravity', 'expert', 0, 1, ?)",
            (f"{now:%Y-%m-%dT%H:%M:%SZ}",),
        )
    assert iterate.continue_backlog(settings, now=now) is None and len(left) == 40  # 剛失敗過
    iterate.continue_backlog(settings, now=now + timedelta(hours=1))
    assert not left


def test_fast_backlog_keeps_going_until_the_quota_runs_out(settings, flow, monkeypatch):
    flow["fail"] = False
    settings.backlog.fast = True
    monkeypatch.setattr(weekly, "ready", lambda settings: True)
    counts = [50, 50, 50, 0, 50, 0]
    monkeypatch.setattr(
        backlog,
        "evaluate",
        lambda *a: {"evaluated": counts.pop(0), "limit": 0, "finish_on": "2099-01-05"},
    )
    monkeypatch.setattr(backlog, "waiting", lambda *a: [1])
    assert iterate.continue_backlog(settings) is None  # 今天還沒推薦
    iterate.run_weekly(settings, "daily")
    assert iterate.continue_backlog(settings) == 100  # 額度用完就停
    assert saved_status(settings)["backlog"]["finish_on"] == "2099-01-05"
    assert iterate.continue_backlog(settings) == 50  # 恢復後接著做
    # 每一批都留下開始與結束：每日流程 1 批、第一次 3 批、恢復後 2 批。
    assert _noted_backlog(settings) == ["start", "end"] * 6


def test_backlog_stops_for_the_day_when_its_share_is_used(settings, flow, monkeypatch):
    flow["fail"] = False
    monkeypatch.setattr(weekly, "ready", lambda settings: True)
    calls = []

    def evaluate(*args):
        calls.append(1)
        return {"evaluated": 20, "limit": 40, "code": None}

    monkeypatch.setattr(backlog, "evaluate", evaluate)
    monkeypatch.setattr(backlog, "evaluated_on", lambda *a: 20 * len(calls))
    monkeypatch.setattr(backlog, "waiting", lambda *a: [1])
    iterate.run_weekly(settings, "daily")
    now = datetime.now(UTC)
    got = [
        iterate.continue_backlog(settings, now=now + timedelta(minutes=m)) for m in (60, 120, 180)
    ]
    assert got == [20, None, None] and len(calls) == 2


def test_expert_uses_one_standard_after_changing_models(db, settings):
    ids = add_papers(db, 6)
    run = db.execute("INSERT INTO runs (kind, status) VALUES ('recommend', 'done')").lastrowid
    for pid in ids[:3]:
        label(db, pid, 1, "expert")
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading, rater) "
        "VALUES (?, 'calibration', 1, 'expert')",
        (ids[3],),
    )

    def verdict(prompt):
        found = json.loads(prompt[prompt.rindex("\n[") :])
        return {
            "papers": [
                {"id": p["id"], "on_topic": True, "novelty": 0, "extension": 0, "reason_zh": "x"}
                for p in found
            ]
        }

    backup_model, model = FakeProvider(verdict), FakeProvider(verdict)
    settings.llm.models["fake"] = "fake-1"
    backup_model.model = "older"
    assert iterate.judge_new(db, settings, backup_model, run)["judged"] == 0
    assert iterate.judge_new(db, settings, model, run)["judged"] == 3
    rows = db.all("SELECT paper_id, worth_reading FROM latest_feedback ORDER BY paper_id")
    assert [tuple(r) for r in rows] == [(ids[0], 0), (ids[1], 0), (ids[2], 0), (ids[3], 1)]
    assert iterate.judge_new(db, settings, model, run)["judged"] == 0


def test_proposals_prefer_new_papers(db):
    ids = add_papers(db, 4)
    for pid in ids:
        label(db, pid, 1)
    db.execute("UPDATE papers SET backlog = 1 WHERE id = ?", (ids[3],))
    papers, _ = proposals._source_papers(db)
    assert [p.id for p in papers] == [ids[2], ids[1], ids[0], ids[3]]


def test_old_papers_need_a_high_score_and_the_expert(db, settings, monkeypatch):
    settings.backlog.min_quality, settings.backlog.judge = 18, 30
    ids = add_papers(db, 40)
    db.execute("UPDATE papers SET backlog = 1")
    settings.llm.primary = "codex"
    for i, pid in enumerate(ids):
        result = {
            "relevance": 5 if i == 0 else 8,
            "novelty": 9,
            "extension": 8 if i >= 35 else 9,
            "grounded": i != 1,
            "reason_zh": "x",
        }
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'abstract', 'codex', 'm', 'v', ?)",
            (pid, json.dumps(result)),
        )
    label(db, ids[2], 0, "expert")
    assert backlog.to_judge(db, settings) == ids[3:35]

    def verdict(prompt):
        found = json.loads(prompt[prompt.rindex("\n[") :])
        return {
            "papers": [
                {
                    "id": p["id"],
                    "on_topic": True,
                    "novelty": 2 * (p["id"] % 2),
                    "extension": 1,
                    "reason_zh": "x",
                }
                for p in found
            ]
        }

    model = FakeProvider(verdict)
    model.quota = lambda: [QuotaWindow(name="Gemini 5 小時", remaining=0.1245)]
    assert (
        expert.judge_backlog(db, settings, model)["judged"] == 0
    )  # 今天的每日流程還沒做完，先留給它
    db.execute("INSERT INTO runs (kind, status) VALUES ('daily', 'done')")
    assert expert.judge_backlog(db, settings, model)["judged"] == 12  # 停止線以上都能用
    model.quota = lambda: []
    assert expert.judge_backlog(db, settings, model)["judged"] == 18  # 每天最多 30 篇
    assert expert.judge_backlog(db, settings, model)["judged"] == 0
    db.execute("UPDATE feedback SET created_at = datetime(created_at, '-1 day')")
    assert expert.judge_backlog(db, settings, model, least=10)["judged"] == 0  # 先累積
    assert expert.judge_backlog(db, settings, model)["judged"] == 2
    assert backlog.to_judge(db, settings) == []
    # 只有高分的論文，不能用來回測排序。
    assert learning.load_labels(db) == {ids[2]: 0}
    picks = library.search(db, library.Filters(list="picks"), settings)
    assert picks["total"] == sum(pid % 2 for pid in ids[3:35])
    assert library.search(db, library.Filters(list="pending"), settings)["total"] == 0


def test_expert_adds_papers_just_below_the_threshold(db, settings, monkeypatch):
    monkeypatch.setattr(expert, "_CONTRAST", 0)
    settings.llm.primary = "codex"
    settings.daily.min_quality = 15
    ids = add_papers(db, 20)

    def daily(count):
        run = db.execute(
            "INSERT INTO runs (kind, status, stats) VALUES ('recommend', 'done', ?)",
            (json.dumps({"mode": "daily"}),),
        ).lastrowid
        for position, pid in enumerate(add_papers(db, count, start=100 * run), start=1):
            db.execute(
                "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
                "VALUES (?, ?, ?, 'ranked', 'x')",
                (run, pid, position),
            )
            label(db, pid, 1, "expert")
            db.execute(
                "INSERT INTO feedback_models SELECT max(id), 'fake-1', 'daily' FROM feedback"
            )
        return run

    for i, pid in enumerate(ids):
        extension = 9 if i < 7 else 8 if i < 9 else 7 if i < 15 else 10
        result = {"relevance": 8, "novelty": 5, "extension": extension, "grounded": True}
        result |= {"reason_zh": "理由", "evidence": []}
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'abstract', 'codex', 'm', 'v', ?)",
            (pid, json.dumps(result)),
        )

    def verdict(prompt):
        found = json.loads(prompt[prompt.rindex("\n[") :])
        return {
            "papers": [
                {
                    "id": p["id"],
                    "on_topic": True,
                    "novelty": 2 * (p["id"] % 2),
                    "extension": 1,
                    "reason_zh": "x",
                }
                for p in found
            ]
        }

    model = FakeProvider(verdict)
    first = daily(3)
    result = iterate.judge_new(db, settings, model, first)
    # 14 分的先看，每天最多五篇，值得讀的補進當天推薦。
    seen = {r[0] for r in db.all("SELECT paper_id FROM feedback WHERE novelty IS NOT NULL")}
    assert len(seen) == result["rescue_asked"] == 5 and seen <= set(ids[:7])
    added = {
        r["paper_id"]
        for r in db.all(
            "SELECT * FROM recommendations WHERE run_id = ? AND slot = 'explore'", (first,)
        )
    }
    assert added == {pid for pid in seen if pid % 2} and result["rescued"] == len(added)
    # 推薦將滿時只補剩下的名額，看不完的隔天再看，最後才輪到 13 分。
    assert iterate.judge_new(db, settings, model, daily(14))["rescue_asked"] == 1
    assert "rescue_asked" not in iterate.judge_new(db, settings, model, daily(15))
    assert iterate.judge_new(db, settings, model, daily(0))["rescue_asked"] == 3
    assert expert.rescued(db) == set(ids[:9])
    assert "rescue_asked" not in iterate.judge_new(db, settings, model, daily(0))
    # 可以學偏好，但不影響回測。
    assert set(ids[:9]).isdisjoint(learning.load_labels(db))
    assert set(ids[:9]) <= set(learning.load_labels(db, learning.TASTE))


@pytest.mark.parametrize(("worth", "active"), [(4, False), (5, True)])
def test_rescue_stops_when_it_rarely_helps(db, worth, active):
    for i, pid in enumerate(add_papers(db, 50)):
        assert expert.rescue_stats(db)["active"]
        label(db, pid, int(i < worth), "expert")
        db.execute("INSERT INTO feedback_models SELECT max(id), 'm', 'rescue' FROM feedback")
    assert expert.rescue_stats(db) == {"judged": 50, "worth_reading": worth, "active": active}


def scored(db, pid, extension, version="v"):
    """摘要評估為 5 分新穎加上 extension 分延伸。"""
    result = {"relevance": 8, "novelty": 5, "extension": extension, "grounded": True}
    result |= {"reason_zh": "理由", "evidence": []}
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'abstract', 'codex', 'm', ?, ?)",
        (pid, version, json.dumps(result)),
    )


def daily_run(db):
    return db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('recommend', 'done', '{\"mode\": \"daily\"}')"
    ).lastrowid


def test_contrast_is_drawn_evenly_from_the_papers_first_scored_today(db, settings):
    settings.llm.primary = "codex"
    ids = add_papers(db, 30)
    for i, pid in enumerate(ids):
        scored(db, pid, 9 if i % 2 else 4)
    # 前幾天評估過的，就算今天又評估一次也不抽。
    db.execute(
        "UPDATE evaluations SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-2 days') "
        "WHERE paper_id <= ?",
        (ids[9],),
    )
    scored(db, ids[0], 9, version="v2")
    drawn = Counter(pid for run in range(3000) for pid in expert._contrast(db, settings, run, []))
    assert set(drawn) == set(ids[10:])
    near = sum(drawn[pid] for i, pid in enumerate(ids) if i % 2)
    assert 0.47 < near / drawn.total() < 0.53


def test_contrast_worth_reading_joins_the_recommendations(db, settings):
    settings.llm.primary = "codex"
    near, low = add_papers(db, 2)
    scored(db, near, 9)
    scored(db, low, 4)

    def all_good(prompt):
        found = json.loads(prompt[prompt.rindex("\n[") :])
        item = {"on_topic": True, "novelty": 2, "extension": 1, "reason_zh": "x"}
        return {"papers": [item | {"id": p["id"]} for p in found]}

    run = daily_run(db)
    iterate.judge_new(db, settings, FakeProvider(all_good), run)
    # 分數太低的對照只用來比較，不推薦。
    assert [r[0] for r in db.all("SELECT paper_id FROM recommendations")] == [near]
    assert expert.rescued(db) == {near}
    # 用途仍是隨機對照，不影響補選的成功率。
    assert {r[0] for r in db.all("SELECT purpose FROM feedback_models")} == {"daily"}
    assert expert.rescue_stats(db)["judged"] == 0
    assert set(learning.load_labels(db)) == {near, low}
    # 通知分開寫，不高估推薦的成效。
    title, body = notify._finished(db, {"recommend": {"result": run}})
    assert "1 篇新論文" in title and "其中 1 篇是 AI 專家補選" in body and "值得讀" not in body


def test_old_exploration_is_not_mistaken_for_a_rescue(db, settings):
    pid = add_papers(db, 1)[0]
    db.execute(
        "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
        "VALUES (?, ?, 1, 'explore', 'x')",
        (daily_run(db), pid),
    )
    assert expert.rescued(db) == set()


def test_failed_coverage_check_never_affects_the_recommendation(settings, flow, monkeypatch):
    def check(*a):
        assert flow["recommend"] == 1  # 推薦已經完成
        raise sources.SourceError("arXiv 連線失敗")

    flow["fail"] = False
    monkeypatch.setattr(coverage, "check", check)
    run_id = iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        assert db.one("SELECT status FROM runs WHERE id = ?", (run_id,))["status"] == "done"
        assert db.one("SELECT status FROM runs WHERE kind = 'daily'")["status"] == "done"
        assert coverage.due(db, settings)  # 明天再試
    step = saved_status(settings)["steps"]["coverage"]
    assert (step["state"], step["code"]) == ("failed", "network")


def test_near_misses_use_the_same_scale_as_the_threshold(db, settings):
    """讀過全文後平均低 0.8 分。摘要 16 分換算後未達 15.5，要算成只差一點，不能兩邊都不算。"""
    settings.llm.primary = "codex"
    ids = add_papers(db, 5)
    for pid, extension in zip(ids, (9, 8, 7, 6, 5), strict=True):  # 17 到 13 分
        result = {"relevance": 8, "novelty": 8, "extension": extension, "grounded": True}
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'abstract', 'codex', 'm', 'v', ?)",
            (pid, json.dumps(result)),
        )
    run = daily_run(db)
    db.execute("UPDATE runs SET stats = json_set(stats, '$.abstract_shift', -0.8)")
    assert expert._near_misses(db, settings, run) == ids[1:3]
    # 讀過全文的直接用全文分數，不換算：17 分的摘要讀完全文剩 15 分，15 分的剩 12 分。
    for pid, extension, reason in ((ids[0], 7, "全文理由"), (ids[2], 4, "x")):
        result = {"relevance": 8, "novelty": 8, "extension": extension, "grounded": True}
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'deep', 'codex', 'm', 'v', ?)",
            (pid, json.dumps(result | {"reason_zh": reason, "evidence": []})),
        )
    assert expert._near_misses(db, settings, run) == [ids[1], ids[0]]
    expert._recommend(db, settings, run, ids[0])
    row = db.one("SELECT reason_zh FROM recommendations WHERE paper_id = ?", (ids[0],))
    assert row["reason_zh"] == "全文理由"


def test_old_settings_with_reviewer_still_work(tmp_path):
    from autolit.core import load_settings

    (tmp_path / "config.local.yaml").write_text("llm:\n  reviewer: null\n", encoding="utf-8")
    assert load_settings(tmp_path).llm.expert is None


class Named(FakeProvider):
    def __init__(self, name, model):
        super().__init__({})
        self.name, self.model = name, model


@pytest.fixture
def experts(settings, monkeypatch):
    settings.llm.expert = "antigravity"
    settings.llm.models["antigravity"] = "neon"
    settings.llm.expert_backups = ["antigravity/hydrogen", "ollama/local"]
    monkeypatch.setattr(llm, "get_llm", lambda *a: Named("antigravity", "neon"))
    monkeypatch.setattr(llm, "build", lambda s, name, model: Named(name, model))


def called(db, now, model, days_ago, error=None, provider="antigravity"):
    db.execute(
        "INSERT INTO llm_calls (provider, model, purpose, ok, seconds, error, created_at) "
        "VALUES (?, ?, 'expert', ?, 1, ?, ?)",
        (provider, model, int(error is None), error,
         f"{now - timedelta(days=days_ago):%Y-%m-%dT%H:%M:%SZ}"),
    )  # fmt: skip


def test_expert_changes_only_when_the_usual_one_stays_broken(db, settings, experts):
    now = datetime(2027, 6, 30, tzinfo=UTC)

    def chosen(at=now):
        return expert.choose(db, settings, now=at).model

    assert chosen() == "neon"
    called(db, now, "neon", 5)
    called(db, now, "neon", 1.5, "登入過期")
    called(db, now, "neon", 0, "登入過期")
    assert chosen() == "neon"  # 還不到兩天，可能只是暫時的
    called(db, now, "neon", -1, "登入過期")
    later = now + timedelta(days=1)
    assert chosen(later) == "hydrogen"
    # 每隔幾天再試一次原本的，成功後就換回來。
    assert chosen(later + timedelta(days=8)) == "neon"
    called(db, now, "hydrogen", -1, "登入過期")
    called(db, now, "hydrogen", -4, "登入過期")
    assert chosen(now + timedelta(days=4)) == "local"
    called(db, now, "neon", -4)
    assert chosen(now + timedelta(days=4)) == "neon"


def test_expert_waits_for_quota_to_come_back(db, settings, experts):
    now = datetime(2027, 6, 30, tzinfo=UTC)
    for days_ago in range(7, -1, -1):
        called(db, now, "neon", days_ago, "Gemini 每週額度剩 19%")
    assert expert.choose(db, settings, now=now).model == "neon"


def test_expert_works_without_the_usual_program(db, settings, experts, monkeypatch):
    def gone(*args):
        raise LLMError("找不到 Antigravity CLI")

    monkeypatch.setattr(llm, "get_llm", gone)
    assert expert.choose(db, settings).model == "hydrogen"
    settings.llm.expert_backups = []
    with pytest.raises(LLMError, match="找不到"):
        expert.choose(db, settings)


def test_backup_expert_does_not_judge_old_verdicts_again(settings, experts):
    assert not expert._is_backup(settings, Named("antigravity", "neon"))
    assert expert._is_backup(settings, Named("antigravity", "hydrogen"))
    assert expert._is_backup(settings, Named("ollama", "local"))


@pytest.fixture
def broken_codex(settings, flow, monkeypatch):
    """真正的 CodexProvider 與更新流程，只替換外部程式與網路。舊版壞的方式由 how 決定。"""
    from autolit.llm import codex, update

    state = {"how": "unreadable", "new_ok": True, "installed": []}
    settings.llm.primary, settings.llm.expert = "codex", None
    good = {"rateLimits": {"primary": {"usedPercent": 5}, "secondary": {"usedPercent": 5}}}

    def put(folder, version):
        exe = folder / "node_modules/@openai/codex-win32-x64/vendor/x/bin/codex.exe"
        exe.parent.mkdir(parents=True)
        exe.write_text(version, encoding="utf-8")

    def works(exe):
        return "0.181.0" in exe.read_text(encoding="utf-8") and state["new_ok"]

    def rpc(exe, method, *args, **kwargs):
        if method == "account/read":
            fine = {"account": {"type": "chatgpt"}}
            old = {
                "logged_out": {"account": None},
                "api_key": {"account": {"type": "apiKey"}},
                "field": {"user": {"type": "chatgpt"}},
                "type_field": {"account": {"kind": "chatgpt"}},
                "type_name": {"account": {"type": "chatgptPlan"}},
            }
            return fine if works(exe) else old.get(state["how"], fine)
        if method == "model/list":
            return {"data": [{"model": settings.llm.models["codex"]}]}
        if state["how"] == "drained":
            return {"rateLimits": {"rateLimitReachedType": "primary"}}
        if works(exe) or state["how"] not in ("unreadable", "format"):
            return good
        if state["how"] == "format":
            return {"rateLimits": {"primary": {"used": 5}, "secondary": {"used": 5}}}
        raise LLMError("Codex 沒有回應")

    def run(args, *, cwd, **kwargs):
        if not works(Path(args[0])):
            failed = {"type": "turn.failed", "error": {"message": "please upgrade the CLI"}}
            return 1, json.dumps(failed), ""
        (cwd / "answer.json").write_text('{"sum": 42}', encoding="utf-8")
        return 0, json.dumps({"type": "turn.completed", "usage": {}}), ""

    def install(version, folder):
        state["installed"].append(version)
        put(folder, version)

    def recommend(db, settings, model, **kwargs):
        update.complete_and_log(db, model, "p", update._SCHEMA, purpose="abstract")
        return db.execute(
            "INSERT INTO runs (kind, depth, status) VALUES ('recommend', 'deep', 'done')"
        ).lastrowid

    put(settings.data_dir / "tools", "0.180.0")
    monkeypatch.setattr(llm, "get_llm", lambda s, role: codex.CodexProvider(s))
    monkeypatch.setattr(codex, "_rpc", rpc)
    monkeypatch.setattr(codex, "run", run)
    monkeypatch.setattr(ranking, "recommend", recommend)
    monkeypatch.setattr(update, "_install", install)
    monkeypatch.setattr(update, "_installed", lambda exe: exe.read_text(encoding="utf-8"))
    monkeypatch.setattr(
        update, "_latest", lambda now, skip=(), **k: None if "0.181.0" in skip else "0.181.0"
    )
    monkeypatch.setattr("autolit.iterate.weekly._reachable", lambda *a: True)
    codex.save_state(settings, {"checked": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"})
    return state


@pytest.mark.parametrize(
    "how", ["unreadable", "format", "refused", "field", "type_field", "type_name"]
)
def test_broken_codex_is_replaced_the_same_day(settings, broken_codex, how):
    broken_codex["how"] = how
    with pytest.raises(LLMError):
        iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        # 不必等一小時，下一次排程檢查就重跑。
        assert iterate.due(db, settings, "daily")
    assert iterate.run_weekly(settings, "daily")
    with open_db(settings) as db:
        rows = db.all("SELECT status, stats FROM runs WHERE kind = 'daily'")
        assert [row["status"] for row in rows] == ["done"]
        stats = json.loads(rows[0]["stats"])
        assert stats["steps"]["tools"]["result"]["version"] == "0.181.0"
        assert "failures" not in stats and "repaired" not in stats
        assert not iterate.due(db, settings, "daily")


@pytest.mark.parametrize("how", ["drained", "logged_out", "api_key"])
def test_nothing_is_downloaded_when_codex_itself_is_fine(settings, broken_codex, how):
    broken_codex["how"] = how
    with pytest.raises(LLMError):
        iterate.run_weekly(settings, "daily")
    assert not broken_codex["installed"]


def test_keeps_the_version_when_the_new_one_is_broken_too(settings, broken_codex):
    from autolit.llm import codex

    broken_codex["new_ok"] = False
    for _ in range(3):
        with pytest.raises(LLMError):
            iterate.run_weekly(settings, "daily")
    assert broken_codex["installed"] == ["0.181.0"]
    assert codex.find_codex(settings).read_text(encoding="utf-8") == "0.180.0"
    with open_db(settings) as db:
        assert not iterate.due(db, settings, "daily")


def test_paused_model_is_not_touched_by_the_daily_flow(settings, flow, monkeypatch):
    from autolit import llm
    from autolit.llm import update

    flow["fail"] = False
    settings.llm.primary, settings.llm.paused = "codex", ["codex"]

    def touched(*args, **kwargs):
        raise AssertionError("暫停時不能使用")

    monkeypatch.setitem(llm.PROVIDERS, "codex", touched)
    for name in ("codex_update", "repair", "undo_if_broken"):
        monkeypatch.setattr(update, name, touched)
    for module, name in ((follow_up, "track"), (proposals, "propose_directions")):
        monkeypatch.setattr(module, name, touched)
    monkeypatch.setattr(follow_up, "tracked", lambda db: [1])
    iterate.run_weekly(settings, "daily")
    saved = saved_status(settings)
    assert saved["steps"]["recommend"]["state"] == "ok"
