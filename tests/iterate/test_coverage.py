from __future__ import annotations

import json
from datetime import date

import httpx
import numpy as np
import pytest

from autolit import sources
from autolit.core import Paper, get_paper, upsert_paper
from autolit.iterate import coverage, status
from autolit.ranking.errors import EmbeddingError
from autolit.sources.base import Record, TopicFilter

SINCE, UNTIL = date(2026, 12, 1), date(2026, 12, 7)
KINDS = {"caught": "RAG study", "missed": "Evidence helper", "far": "Protein folding"}


def record(number: int, kind: str, **raw) -> Record:
    arxiv_id = f"2612.{number:05d}"
    paper = Paper(
        title=f"{KINDS[kind]} {number}",
        abstract=f"{kind} abstract about evidence ledger design",
        authors=[f"Author {number}"],
        arxiv_id=arxiv_id,
        published_at=date(2026, 12, 3),
    )
    return Record(paper, arxiv_id, raw)


def vector(text: str) -> np.ndarray:
    """已收錄與漏抓的方向相近，離題的不同。加一點固定的雜訊，分數才有高低。"""
    rng = np.random.default_rng(sum(text.encode()))
    base = np.zeros(16)
    if "far" in text:
        base[1] = 1
    else:
        base[0] = 1
    out = (base + rng.normal(0, 0.05, 16)).astype(np.float32)
    return out / np.linalg.norm(out)


@pytest.fixture
def week(monkeypatch):
    """一週的論文：40 篇符合主題規則、6 篇漏抓、100 篇離題。"""
    kinds = ["caught"] * 40 + ["missed"] * 6 + ["far"] * 100
    records = [record(i, kind) for i, kind in enumerate(kinds, 1)]
    monkeypatch.setattr(sources, "submitted", lambda *a: records)
    fake = lambda settings, texts: np.stack([vector(t) for t in texts])  # noqa: E731
    monkeypatch.setattr(coverage, "embed", fake)
    monkeypatch.setattr("autolit.ranking.embedding.embed", fake)
    monkeypatch.setattr(
        coverage,
        "_ask",
        lambda s, rs: np.array([-9.0 if "far" in r.paper.abstract else 9 for r in rs]),
    )
    return records


def evaluated(db, settings, number, kind="caught", relevance=9):
    """已評估過的論文。"""
    r = record(number, kind)
    r.paper.published_at = date(2026, 11, 20)
    pid, _ = upsert_paper(db, r.paper, source="arxiv", external_id=r.external_id, raw=r.raw)
    judge(db, settings, pid, relevance)
    db.execute(
        "INSERT OR REPLACE INTO embeddings (paper_id, model, vector) VALUES (?, ?, ?)",
        (pid, settings.embedding.model, vector(kind).tobytes()),
    )
    return pid


def judge(db, settings, paper_id, relevance):
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'abstract', ?, 'm', 'v', ?)",
        (paper_id, settings.llm.primary, json.dumps({"relevance": relevance, "topic": "memory"})),
    )


@pytest.fixture
def examples(db, settings):
    return [evaluated(db, settings, 90000 + i) for i in range(25)]


def added(db):
    rows = db.all("SELECT p.title FROM coverage_papers c JOIN papers p ON p.id = c.paper_id")
    return sorted(row["title"] for row in rows)


def test_adds_only_close_papers_and_never_twice(db, settings, week, examples):
    week.append(record(500, "missed", withdrawn=True))
    result = coverage.check(db, settings, SINCE, UNTIL)
    assert (result["checked"], result["caught"], result["added"]) == (146, 40, 6)
    assert added(db) == [f"Evidence helper {i}" for i in range(41, 47)]
    # 補進的是一般的新論文，會照正常流程評估。
    row = db.one("SELECT * FROM coverage_papers c JOIN papers p ON p.id = c.paper_id")
    assert row["backlog"] == 0 and row["near_id"] in examples
    assert coverage.check(db, settings, SINCE, UNTIL)["added"] == 0


def test_limit_also_counts_an_interrupted_check(db, settings, week, examples):
    settings.coverage.limit = 4
    assert coverage.check(db, settings, SINCE, UNTIL)["added"] == 4
    assert coverage.check(db, settings, SINCE, UNTIL)["added"] == 0


def test_without_local_model_fewer_papers_are_added_and_noted(
    db, settings, week, examples, monkeypatch
):
    monkeypatch.setattr(coverage, "_ask", lambda *a: None)
    result = coverage.check(db, settings, SINCE, UNTIL)
    assert "沒有安裝" in result["note"] and "最多補 5 篇" in result["note"]
    assert 0 < result["added"] <= 5 and all("Evidence" in title for title in added(db))


def failed_day(db, day, code="model"):
    db.execute(
        "INSERT INTO runs (kind, status, stats, started_at) VALUES ('daily', 'done', ?, ?)",
        (json.dumps({"steps": {"coverage": {"error": "x", "code": code}}}), f"{day}T04:00:00Z"),
    )


def test_failing_local_model_waits_some_days_then_uses_vectors(
    db, settings, week, examples, monkeypatch
):
    def broken(*a):
        raise coverage.LocalModelError("逾時")

    monkeypatch.setattr(coverage, "_ask", broken)
    failed_day(db, "2027-01-01")
    failed_day(db, "2027-01-02")
    failed_day(db, "2027-01-02")  # 同一天重跑只算一天
    failed_day(db, "2027-01-03", code="network")
    with pytest.raises(coverage.LocalModelError):
        coverage.check(db, settings, SINCE, UNTIL)
    assert added(db) == []
    failed_day(db, "2027-01-04")
    result = coverage.check(db, settings, SINCE, UNTIL)
    assert result["until"] == "2026-12-07" and 0 < result["added"] <= 5
    assert "連續幾天" in result["note"]
    # 完成後重新計算天數，下一週仍先試本機模型。
    db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('daily', 'done', ?)",
        (json.dumps({"steps": {"coverage": {"result": result}}}),),
    )
    assert coverage._failed_days(db) == 0


def test_too_few_examples_waits_without_connecting(db, settings, week, monkeypatch):
    calls = []
    monkeypatch.setattr(sources, "submitted", lambda *a: calls.append(a) or week)
    for i in range(coverage._NEIGHBOURS - 1):
        evaluated(db, settings, 90000 + i)
    # 這段期間的論文是檢查對象，不算例子。
    inside = evaluated(db, settings, 95000)
    db.execute("UPDATE papers SET published_at = ? WHERE id = ?", (str(SINCE), inside))
    result = coverage.check(db, settings, SINCE, UNTIL)
    assert calls == [] and added(db) == [] and "until" not in result
    step = status._partial(settings, "coverage", result)
    assert (step["state"], step["code"]) == ("partial", "few_examples")
    # 夠了就自動恢復。
    evaluated(db, settings, 95001)
    assert coverage.check(db, settings, SINCE, UNTIL)["added"] and len(calls) == 1


def test_old_evaluations_still_count_after_changing_the_primary_model(db, settings, week, examples):
    settings.llm.primary = "ollama"
    assert coverage.check(db, settings, SINCE, UNTIL)["added"] == 6
    # 同一篇有新模型的評估時，以新的為準。
    judge(db, settings, examples[0], 2)
    good, bad = coverage._examples(db, settings, set())
    assert examples[0] in bad.ids and examples[0] not in good.ids


def test_collected_paper_without_arxiv_number_is_not_added(db, settings, week, examples):
    title = {"title": "Evidence helper 41", "authors": ["Author 41"]}
    upsert_paper(db, Paper(**title, acl_id="2026.x.1"), source="acl", external_id="1")
    upsert_paper(db, Paper(title="Other name", doi="10.1/z"), source="openalex", external_id="W2")
    week[41].paper.doi = "10.1/z"  # Evidence helper 42
    result = coverage.check(db, settings, SINCE, UNTIL)
    assert result["caught"] == 42 and result["added"] == len(added(db)) > 0
    assert not {"Evidence helper 41", "Evidence helper 42", "Other name"} & set(added(db))


def test_empty_answer_from_arxiv_is_a_failure(db, settings, examples, monkeypatch):
    monkeypatch.setattr(sources, "submitted", lambda *a: [])
    with pytest.raises(sources.SourceError):
        coverage.check(db, settings, SINCE, UNTIL)


def test_added_papers_never_widen_the_examples(db, settings, examples):
    good = evaluated(db, settings, 1, "missed", relevance=10)
    bad = evaluated(db, settings, 2, "missed", relevance=2)
    for pid in (good, bad):
        db.execute("INSERT INTO coverage_papers (paper_id, score) VALUES (?, 1)", (pid,))
    positive, negative = coverage._examples(db, settings, {"2612.90000"})
    assert set(positive.ids) == set(examples[1:])  # 這次要檢查的論文不當例子
    assert negative.ids == [bad]


def test_one_full_week_at_a_time(db):
    def done(until):
        stats = json.dumps({"steps": {"coverage": {"result": {"until": until}}}})
        db.execute("INSERT INTO runs (kind, status, stats) VALUES ('daily', 'done', ?)", (stats,))

    today = date(2027, 1, 10)
    first = (date(2026, 12, 27), date(2027, 1, 2))
    assert coverage.window(db, today) == first
    # 失敗的那次沒有 until，隔天會再試同一週，已抓到的部分才能沿用。
    db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('daily', 'done', ?)",
        (json.dumps({"steps": {"coverage": {"error": "x"}}}),),
    )
    assert coverage.window(db, date(2027, 1, 11)) == first
    done("2027-01-02")
    assert coverage.window(db, date(2027, 1, 11)) is None
    assert coverage.window(db, date(2027, 1, 12)) == (date(2027, 1, 3), date(2027, 1, 9))
    # 很久沒開機時最多往前四週，一次補一週。
    assert coverage.window(db, date(2027, 6, 30)) == (date(2027, 5, 30), date(2027, 6, 5))
    assert coverage.window(db, date(2027, 7, 1)) == (date(2027, 5, 30), date(2027, 6, 5))


def test_can_be_turned_off(db, settings):
    assert coverage.due(db, settings)
    settings.coverage.limit = 0
    assert coverage.due(db, settings) is None


def reply(yes, no):
    tokens = [{"token": " Yes", "logprob": yes}, {"token": "no", "logprob": no}]
    return {"logprobs": [{"top_logprobs": tokens}]}


@pytest.fixture
def ollama(monkeypatch):
    """依序回應的假 Ollama。最後一個會一直重複。"""
    real, seen = httpx.Client, []

    def start(*answers):
        seen.clear()

        def handler(request):
            seen.append(json.loads(request.content))
            answer = answers[min(len(seen), len(answers)) - 1]
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(
            httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
        )
        return seen

    return start


PAPERS = [record(1, "missed"), record(2, "missed")]


def test_local_model_answers_become_scores(settings, ollama):
    seen = ollama(httpx.Response(200, json=reply(-0.5, -2.5)))
    assert coverage._ask(settings, PAPERS).tolist() == [2.0, 2.0]
    assert seen[0]["model"] == settings.coverage.model and seen[0]["options"]["num_predict"] == 1


def test_one_timeout_is_retried(settings, ollama):
    seen = ollama(httpx.ReadTimeout("slow"), httpx.Response(200, json=reply(-0.5, -2.5)))
    assert coverage._ask(settings, PAPERS).tolist() == [2.0, 2.0]
    assert len(seen) == 3


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.Response(200, json={"message": {"content": "yes"}}),
    ],
)
def test_repeated_failure_stops_the_check(settings, ollama, answer):
    seen = ollama(answer)
    with pytest.raises(coverage.LocalModelError) as error:
        coverage._ask(settings, PAPERS)
    assert len(seen) == 2 and status.reason_code(error.value) == "model"


def test_too_slow_model_does_not_block_the_flow(settings, ollama, monkeypatch):
    ollama(httpx.Response(200, json=reply(-0.5, -2.5)))
    monkeypatch.setattr(coverage, "_ASK_TOTAL", -1.0)
    with pytest.raises(coverage.LocalModelError):
        coverage._ask(settings, PAPERS)


def test_missing_model_uses_vectors(settings, ollama):
    seen = ollama(httpx.Response(404, json={"error": "model not found"}))
    assert coverage._ask(settings, PAPERS) is None and len(seen) == 1
    settings.coverage.model = None
    assert coverage._ask(settings, PAPERS) is None and len(seen) == 1


def test_suggests_common_terms_but_not_broad_ones(settings):
    on_topic = TopicFilter(settings)
    confirmed = [f"Evidence ledger {n}\nlanguage model with agent memory" for n in "abc"]
    weekly = [(record(i, "missed"), True) for i in range(3)]
    broad = Record(Paper(title="A language model", abstract="x"), "2612.1")
    found = coverage.suggest(confirmed, weekly + [(broad, False)] * 11, on_topic)
    terms = [item["term"] for item in found]
    assert "evidence ledger" in terms
    assert next(x for x in found if x["term"] == "evidence ledger")["weekly"] == 3
    # 太常見的，以及規則裡已有的詞都不列。
    assert not any("language model" in t or t == "agent memory" for t in terms)
    assert coverage.suggest(confirmed[:2], weekly, on_topic) == []


def test_progress_counts_only_checked_weeks(db, settings, week, examples):
    assert coverage.progress(db, settings) is None
    result = coverage.check(db, settings, SINCE, UNTIL)
    ids = [row["paper_id"] for row in db.all("SELECT paper_id FROM coverage_papers")]
    judge(db, settings, ids[0], 9)
    judge(db, settings, ids[1], 3)
    db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('daily', 'done', ?)",
        (json.dumps({"steps": {"coverage": {"result": result}}}),),
    )
    db.execute("UPDATE papers SET published_at = ? WHERE id = ?", (str(SINCE), examples[0]))
    found = coverage.progress(db, settings)
    assert (found["total_added"], found["judged"], found["relevant"]) == (6, 2, 1)
    assert found["waiting"] == 4
    assert found["caught_relevant"] == 1


def test_status_explains_a_failed_check():
    exc = EmbeddingError("沒有啟動")
    assert status.reason_code(exc) == "ollama"
    assert (
        status.STEPS.index("backlog")
        < status.STEPS.index("coverage")
        < status.STEPS.index("backup")
    )


def test_paper_keeps_its_mark_after_merging(db, settings):
    found = record(7, "missed").paper
    other = Paper(title=found.title, authors=["Someone Else"], doi="10.1/x")
    first, _ = upsert_paper(db, other, source="openalex", external_id="W1")
    second, _ = upsert_paper(db, found, source="arxiv", external_id=found.arxiv_id)
    assert first != second
    db.execute("INSERT INTO coverage_papers (paper_id, score) VALUES (?, 1)", (second,))
    both = found.model_copy(update={"doi": "10.1/x"})
    kept, _ = upsert_paper(db, both, source="openalex", external_id="W1")
    assert (kept, get_paper(db, second)) == (first, None)
    assert db.one("SELECT paper_id FROM coverage_papers")["paper_id"] == first


def test_status_counts_only_when_a_check_or_the_flow_finishes(db, settings, monkeypatch):
    calls = []
    monkeypatch.setattr(
        coverage, "progress", lambda *a: calls.append(1) or {"until": "2026-12-07", "n": len(calls)}
    )

    def run(steps):
        return db.execute(
            "INSERT INTO runs (kind, status, stats) VALUES ('daily', 'running', ?)",
            (json.dumps({"steps": steps}),),
        ).lastrowid

    def shown(run_id, **options):
        status.update(db, settings, run_id, **options)
        row = db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))
        return json.loads(row["stats"])["status"]["coverage"]

    first = run({"coverage": {"result": {"until": "2026-12-07"}}})
    assert shown(first)["n"] == 1 and shown(first)["n"] == 1
    assert shown(first, final=True)["n"] == 2
    # 下一次流程還沒做到時，先沿用上次的數字。
    second = run({"coverage": {"error": "x", "code": "model"}})
    assert shown(second)["n"] == 2 and len(calls) == 2
