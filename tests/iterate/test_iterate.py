from __future__ import annotations

import json

import numpy as np
import pytest

from autolit import iterate, llm, ranking, sources
from autolit.core import FetchReport, LLMError, Paper, open_db, ranker_version, upsert_paper
from autolit.core.llm import FakeProvider
from autolit.iterate import learning, proposals, versions, weekly
from autolit.sources import cloud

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


def add_evaluation(db, pid, novelty, extension, provider="codex"):
    result = {"relevance": 8, "novelty": novelty, "extension": extension}
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'abstract', ?, 'm', 'v', ?)",
        (pid, provider, json.dumps(result)),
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


def test_random_labels_do_not_look_learnable(db, settings, labelled):
    rng = np.random.default_rng(1)
    vectors = {p: rng.normal(size=1024).astype(np.float32) for p in labelled}
    labels = {p: i % 2 for i, p in enumerate(labelled)}
    result = learning.auc(learning.out_of_fold(vectors, labels), labels)
    assert result["low"] < 0.5 < result["high"] or result["auc"] < 0.5


def test_expert_labels_are_disclosed_and_give_way_to_the_user(db, settings, labelled):
    db.execute("UPDATE feedback SET rater = 'expert'")
    assert iterate.evaluate(db, settings)["raters"] == {"expert": 50}
    assert "專家代評" in versions.advance(db, settings)
    first = ranker_version(db, "candidate")
    assert first.params.preference.raters == {"expert": 50}
    # 專家的標記不計入線上比較。
    run = db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('recommend', 'done', ?)",
        (json.dumps({"candidate_version_id": first.id}),),
    ).lastrowid
    db.execute(
        "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh, "
        "ranker_version_id) VALUES (?, ?, 1, 'ranked', 'x', ?)",
        (run, labelled[0], first.id),
    )
    assert iterate.comparison(db, first.id)["comparisons"] == 0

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


def check(index, status, ref="0-1"):
    return {
        "index": index,
        "status": status,
        "prior": [{"ref": ref, "difference": "d"}, {"ref": "made-up", "difference": "d"}],
        "counter_evidence": "c",
        "experiment": "e",
        "resources": "r",
        "risks": "k",
    }


def test_proposals_drop_solved_and_invented_references(db, settings, monkeypatch):
    ids = add_papers(db, 3)
    for pid in ids:
        label(db, pid, 1)
    hit = Paper(title="Existing work", arxiv_id="2401.00009", landing_url="https://arxiv.org/x")
    monkeypatch.setattr(proposals, "_arxiv", lambda http, words: [hit])
    checks = {"checks": [check(0, "not_found"), check(1, "solved")]}
    model = FakeProvider(lambda p: directions(ids) if "hypothesis：" in p else checks)
    created = iterate.propose_directions(db, settings, model)
    assert len(created) == 1
    row = db.one("SELECT * FROM proposals")
    body = json.loads(row["body"])
    assert row["status"] == "pending" and body["basis"] == "feedback"
    assert [p["title"] for p in body["prior"]] == ["Existing work"]
    assert body["search"]["scope"] == "本機資料庫與 arXiv"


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
    assert flow["limit"] == 2
    # 雲端正常時，電腦只抓雲端沒有的來源。
    assert set(flow["sources"]) == set(sources.SOURCES) - {"arxiv", "openalex"}
    with open_db(settings) as db:
        assert not iterate.due(db, settings, "daily")
        assert iterate.due(db, settings, "weekly")
        db.execute("UPDATE runs SET started_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 day')")
        assert iterate.due(db, settings, "daily")
    flow["cloud_errors"] = {"arxiv": "雲端還沒有這個來源的結果"}
    iterate.run_weekly(settings, "daily")
    # 隔天只補抓雲端缺少的 arXiv，失敗過的研究提案也不會天天重試。
    assert flow["sources"] == ["arxiv"]
    with open_db(settings) as db:
        rows = db.all("SELECT stats FROM runs WHERE kind = 'daily' ORDER BY id")
        assert ["proposals" in json.loads(r["stats"])["steps"] for r in rows] == [True, False]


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
