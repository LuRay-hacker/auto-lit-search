from __future__ import annotations

import itertools
import json
import re
import zlib
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from autolit import ranking, sources
from autolit.core import (
    LLMError,
    Paper,
    Preference,
    PubStatus,
    QuotaExhausted,
    RankerParams,
    get_paper,
    quote_in_text,
    upsert_paper,
)
from autolit.core.llm import FakeProvider
from autolit.llm.quota import QuotaWindow
from autolit.ranking import (
    RankingError,
    abstract_eval,
    deep_eval,
    embedding,
    evaluations,
    pipeline,
    prefilter,
)
from autolit.ranking.select import Candidate, select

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
    # 複查預設用假模型，單元測試不可以碰到真實模型。
    reviewer = FakeProvider(second_opinion)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)


def add(db, i, *, off_topic=False, **fields):
    if off_topic:
        title = f"Protein folding study {i}"
        abstract = f"We simulate protein number {i} with molecular dynamics on large clusters."
    else:
        title = f"Retrieval-augmented generation method {i}"
        abstract = (
            f"We propose mechanism m{i} a{i} b{i} c{i} for retrieval augmented generation. "
            f"Our method still fails on long questions of type {i} which we leave open."
        )
    paper = Paper(
        **{
            "title": title,
            "abstract": abstract,
            "authors": [f"Author{i} Name{i}"],
            "pub_status": PubStatus.PUBLISHED,
            **fields,
        }
    )
    return upsert_paper(db, paper, source="test", external_id=str(i))[0]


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


def recs(db, run_id):
    return db.all("SELECT * FROM recommendations WHERE run_id = ? ORDER BY position", (run_id,))


def test_recommend_gives_ten_grounded_papers(db, settings):
    for i in range(30):
        add(db, i)
    off = {add(db, i, off_topic=True) for i in range(100, 110)}
    run_id = ranking.recommend(db, settings, FakeProvider(judge), depth="abstract")

    rows = recs(db, run_id)
    assert [r["position"] for r in rows] == list(range(1, 11))
    assert [r["slot"] for r in rows] == ["ranked"] * 8 + ["explore"] * 2
    assert not off & {r["paper_id"] for r in rows}
    for row in rows:
        abstract = db.one("SELECT abstract FROM papers WHERE id = ?", (row["paper_id"],))[0]
        evidence = json.loads(row["evidence"])
        assert evidence and all(quote_in_text(e["quote"], abstract) for e in evidence)
        assert all(set(e) == {"quote", "source"} for e in evidence)
    run = db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
    assert (run["status"], run["depth"]) == ("done", "abstract")
    # 每篇淘汰的論文都有原因。
    assert not db.all("SELECT 1 FROM run_candidates WHERE kept = 0 AND coalesce(reason, '') = ''")


def test_next_run_reuses_evaluations_and_skips_recommended(db, settings):
    for i in range(30):
        add(db, i)
    first = ranking.recommend(db, settings, FakeProvider(judge))
    llm = FakeProvider(judge)
    second = ranking.recommend(db, settings, llm)
    assert llm.prompts == []
    assert first != second
    assert not {r["paper_id"] for r in recs(db, first)} & {r["paper_id"] for r in recs(db, second)}


def test_quota_stops_and_resumes_without_repeating(db, settings):
    for i in range(30):
        add(db, i)
    calls = itertools.count(1)

    def limited(prompt):
        if next(calls) > 1:
            raise QuotaExhausted("額度用完")
        return judge(prompt)

    with pytest.raises(QuotaExhausted):
        ranking.recommend(db, settings, FakeProvider(limited))
    failed = db.one("SELECT * FROM runs")
    assert failed["status"] == "failed" and "額度" in failed["error"]
    done = {r[0] for r in db.all("SELECT paper_id FROM evaluations")}
    assert len(done) == 10

    add(db, 99)  # 續跑時不混入新論文
    llm = FakeProvider(judge)
    run_id = ranking.recommend(db, settings, llm)
    asked = {p["id"] for prompt in llm.prompts for p in papers_in(prompt)}
    assert run_id == failed["id"]
    assert len(asked) == 20 and not asked & done
    assert len(recs(db, run_id)) == 10


def test_bad_quotes_are_retried_then_excluded(db, settings):
    ids = [add(db, i) for i in range(12)]
    bad = ids[0]

    def reply(prompt):
        data = judge(prompt)
        for item in data["papers"]:
            if item["id"] == bad:
                item["novelty_quote"] = "this sentence does not appear anywhere"
        return data

    llm = FakeProvider(reply)
    run_id = ranking.recommend(db, settings, llm)
    assert sum(bad in [p["id"] for p in papers_in(x)] for x in llm.prompts) == 2
    assert bad not in {r["paper_id"] for r in recs(db, run_id)}
    row = db.one(
        "SELECT reason FROM run_candidates WHERE paper_id = ? AND stage = 'abstract'", (bad,)
    )
    assert "依據不足" in row["reason"]


def test_transient_error_is_retried_and_total_failure_raises(db, settings):
    for i in range(10):
        add(db, i)
    calls = 0

    def flaky(prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMError("暫時失敗")
        return judge(prompt)

    assert recs(db, ranking.recommend(db, settings, FakeProvider(flaky)))

    for i in range(20, 25):
        add(db, i)
    with pytest.raises(LLMError):
        ranking.recommend(db, settings, FakeProvider(LLMError("壞掉")))


def test_empty_database_explains_what_to_do(db, settings):
    with pytest.raises(RankingError, match="抓取"):
        ranking.recommend(db, settings, FakeProvider(judge))


def test_pool_rules(db, settings):
    published = add(db, 1)
    add(db, 2, abstract=None)
    old = add(db, 3, pub_status=PubStatus.PREPRINT, published_at="2020-01-01")
    fresh = add(db, 4, pub_status=PubStatus.PREPRINT)
    marked = add(db, 5)
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', 1)", (marked,)
    )
    # 專家認為值得讀的論文，使用者還沒看過，仍可推薦；不值得讀的則排除。
    rejected = add(db, 6)
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading, rater) "
        "VALUES (?, 'calibration', 0, 'expert')",
        (rejected,),
    )
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading, rater) "
        "VALUES (?, 'calibration', 1, 'expert')",
        (published,),
    )
    # 取消標記後恢復成候選；來源中斷、較晚補抓到的預印本也算新論文。
    unmarked = add(db, 7)
    for worth in (1, None):
        db.execute(
            "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', ?)",
            (unmarked, worth),
        )
    ago = (datetime.now(UTC) - timedelta(days=9)).date().isoformat()
    late = add(db, 8, pub_status=PubStatus.PREPRINT, published_at=ago)
    pool = prefilter.candidate_pool(db, settings)
    assert pool == [published, fresh, unmarked, late]
    assert old not in pool


def test_prefilter_puts_topic_first_and_uses_preference(db, settings):
    off = [add(db, i, off_topic=True) for i in range(5)]
    on = [add(db, i) for i in range(10, 15)]
    params = RankerParams()
    order = [r.paper_id for r in prefilter.rank_pool(db, settings, params, off + on)]
    assert set(order[:5]) == set(on)

    liked = on[-1]
    vector = ranking.embed_papers(db, settings, [liked])[liked]
    params.preference = Preference(embedding_model=settings.embedding.model, coef=vector.tolist())
    params.preference_weight = 5
    assert prefilter.rank_pool(db, settings, params, off + on)[0].paper_id == liked

    scores = ranking.baseline_scores(db, settings, off + on)
    for name in ("bm25", "vector"):
        assert set(scores[name]) == set(off + on)
        assert min(scores[name][p] for p in on) > max(scores[name][p] for p in off)


def test_prefilter_cut_limits_one_subtopic_but_fills_quota():
    ranked = [prefilter.Ranked(i, 1 - i / 100, "kg") for i in range(20)]
    ranked += [prefilter.Ranked(i, 0.5 - i / 100, f"s{i}") for i in range(20, 40)]
    dropped = prefilter.cut(ranked, 12)
    kept = {r.paper_id for r in ranked} - set(dropped)
    assert len(kept) == 12 and len(kept & set(range(20))) == 2
    assert "子題" in dropped[2] and "初篩" in dropped[39]
    assert len(prefilter.cut(ranked[:20], 12)) == 8


def candidate(i, topic=None, authors=None, similarity=0.5):
    return Candidate(i, topic or f"t{i}", authors or [f"A{i}"], similarity)


def pick(items, settings, **kwargs):
    pool = {c.paper_id: c for c in items}
    return select(pool, kwargs.pop("active", list(pool)), settings.funnel, 10, **kwargs)


def test_diversity_limits(settings):
    items = [candidate(i, topic="rag") for i in range(6)]
    items += [candidate(i, authors=["Lab Head", f"A{i}"]) for i in range(6, 11)]
    items += [candidate(i) for i in range(11, 25)]
    result = pick(items, settings)
    picked = {p.paper_id for p in result.picked}
    assert len(picked) == 10 and result.relaxed == 0
    assert len(picked & set(range(6))) == 3
    assert len(picked & set(range(6, 11))) == 2
    assert [p.slot for p in result.picked] == ["ranked"] * 8 + ["explore"] * 2


def test_limits_relax_when_candidates_run_out(settings):
    items = [candidate(i, topic="rag") for i in range(12)]
    result = pick(items, settings)
    picked = {p.paper_id for p in result.picked}
    assert len(picked) == 10 and result.relaxed == 7
    assert not picked & set(result.rejected)


def test_two_versions_share_slots_within_limits(settings):
    items = [candidate(i, topic="rag" if i % 2 else None) for i in range(40)]
    for seed in range(20):
        result = pick(
            items, settings, active=list(range(30)), challenger=list(range(39, 9, -1)), seed=seed
        )
        ranked = [p for p in result.picked if p.slot == "ranked"]
        assert len(result.picked) == 10 and len(ranked) == 8
        assert {p.source for p in ranked} == {"active", "candidate"}
        assert sum(p.paper_id % 2 for p in result.picked) <= 3
        assert all(p.source is None for p in result.picked if p.slot == "explore")


def test_candidate_version_is_recorded(db, settings):
    for i in range(40):
        add(db, i)
    params = RankerParams(novelty_weight=0).model_dump_json()
    version = db.execute(
        "INSERT INTO ranker_versions (params, note, status) VALUES (?, '測試', 'candidate')",
        (params,),
    ).lastrowid
    run_id = ranking.recommend(db, settings, FakeProvider(judge))
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    assert stats["candidate_version_id"] == version
    rows = recs(db, run_id)
    assert len(rows) == 10
    assert version in {r["ranker_version_id"] for r in rows}
    assert all(r["ranker_version_id"] is None for r in rows if r["slot"] == "explore")


def test_calibration_is_stratified_and_stable(db, settings):
    for i in range(100):
        add(db, i)
    ids = ranking.calibration_sample(db, settings, 50)
    assert len(set(ids)) == 50
    counts = dict(db.all("SELECT stratum, count(*) FROM calibration_items GROUP BY 1"))
    assert counts == {"high": 20, "boundary": 15, "general": 15}
    add(db, 200)
    assert ranking.calibration_sample(db, settings, 50) == ids


def test_calibration_uses_evaluations_and_refuses_small_pool(db, settings):
    for i in range(20):
        add(db, i)
    with pytest.raises(RankingError, match="20 篇"):
        ranking.calibration_sample(db, settings, 50)
    assert not db.all("SELECT * FROM calibration_items")
    for i in range(20, 100):
        add(db, i)
    ranking.recommend(db, settings, FakeProvider(judge))
    ranking.calibration_sample(db, settings, 50)
    evaluated = {r[0] for r in db.all("SELECT paper_id FROM evaluations")}
    high = {r[0] for r in db.all("SELECT paper_id FROM calibration_items WHERE stratum = 'high'")}
    assert high <= evaluated


def test_near_copy_of_recent_recommendation_is_not_repeated(db, settings):
    for i in range(30):
        add(db, i)
    first = ranking.recommend(db, settings, FakeProvider(judge))
    shown = db.one(
        "SELECT p.* FROM recommendations r JOIN papers p ON p.id = r.paper_id WHERE run_id = ?",
        (first,),
    )
    copy = add(db, 500, title=shown["title"] + " extended", abstract=shown["abstract"])
    llm = FakeProvider(judge)
    second = ranking.recommend(db, settings, llm)
    assert copy not in {r["paper_id"] for r in recs(db, second)}
    # 用額度之前就排除。
    assert copy not in {p["id"] for x in llm.prompts for p in papers_in(x)}
    row = db.one(
        "SELECT reason FROM run_candidates WHERE paper_id = ? AND stage = 'prefilter'", (copy,)
    )
    assert "過度相似" in row["reason"]


FULLTEXT = (
    "Our mechanism routes every query through paper specific module number {id} here. "
    + "Filler text about experiments. " * 50
    + "A remaining limitation is that module {id} cannot handle very long tables."
)


def read(prompt):
    """同時回應摘要評估與深讀的提示。"""
    if '"fulltext"' not in prompt:
        return judge(prompt)
    data = json.loads(prompt[prompt.index("\n{\n") : prompt.rindex("}") + 1])
    module = re.search(r"module number (\d+)", data["fulltext"]).group(1)
    return {
        "relevance": 8,
        "novelty": int(module) % 11,
        "novelty_type": "new_mechanism",
        "extension": dict.fromkeys(abstract_eval.EXTENSION_ITEMS, int(module) % 3),
        "topic": TOPICS[int(module) % len(TOPICS)],
        "closest": [
            {"id": data["neighbors"][0]["id"], "difference_zh": "機制不同。"},
            {"id": 99999, "difference_zh": "不存在的論文。"},
        ],
        "limitation_zh": "無法處理長表格。",
        "next_step_zh": "比較不同表格長度。",
        "plain_zh": "白話",
        "did_zh": "讀過全文的理由。",
        "idea_zh": "推測",
        "novelty_quote": f"routes every query through paper specific module number {module} here",
        "extension_quote": f"limitation is that module {module} cannot handle very long tables",
    }


def second_opinion(prompt):
    return {
        "papers": [
            {
                "id": p["id"],
                "relevance": 8,
                "novelty": 5,
                "extension": dict.fromkeys(abstract_eval.EXTENSION_ITEMS, 1),
                "reason_zh": "同意。",
            }
            for p in papers_in(prompt)
        ]
    }


@pytest.fixture
def no_fulltext(monkeypatch):
    missing = set()

    def get(db, settings, paper_id):
        return None if paper_id in missing else FULLTEXT.format(id=paper_id)

    monkeypatch.setattr(sources, "get_fulltext", get)
    return missing


def test_deep_reads_fulltext_and_averages_review(db, settings, monkeypatch, no_fulltext):
    ids = [add(db, i) for i in range(40)]
    no_fulltext.update(ids[::4])
    reviewer = FakeProvider(second_opinion)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)
    llm = FakeProvider(read)
    run_id = ranking.recommend(db, settings, llm, depth="deep")

    rows = recs(db, run_id)
    assert len(rows) == 10
    # 沒有全文的論文仍可入選，但依據要如實標示為摘要。
    for row in rows:
        source = "abstract" if row["paper_id"] in no_fulltext else "fulltext"
        assert {e["source"] for e in json.loads(row["evidence"])} == {source}
        assert (row["reason_zh"] == "白話\n讀過全文的理由。\n推測") == (source == "fulltext")
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    assert stats["deep_read"] + stats["no_fulltext"] == 20 and stats["reviewed"] == 12
    assert stats["no_fulltext"] > 0
    assert len(reviewer.prompts) == 2
    deep = json.loads(db.one("SELECT result FROM evaluations WHERE stage = 'deep'")[0])
    assert len(deep["closest"]) == 1  # 不在清單上的編號會被丟掉
    assert not db.all("SELECT 1 FROM run_candidates WHERE kept = 0 AND coalesce(reason, '') = ''")


def test_abstract_only_papers_are_compared_on_the_fulltext_scale():
    abstracts = {i: {"novelty": 9, "extension": 10, "topic": "x"} for i in range(6)}
    deep = {i: {"novelty": 7, "extension": 9} for i in range(5)}
    scaled = pipeline._on_deep_scale(abstracts, deep, [5])
    assert scaled == {5: {"novelty": 7, "extension": 9, "topic": "x"}}
    # 比較的論文太少時不換算。
    assert pipeline._on_deep_scale(abstracts, {0: deep[0]}, [5]) == {5: abstracts[5]}


def test_deep_continues_when_review_fails(db, settings, monkeypatch, no_fulltext):
    for i in range(30):
        add(db, i)
    broken = FakeProvider(QuotaExhausted("複查額度用完"))
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: broken)
    run_id = ranking.recommend(db, settings, FakeProvider(read), depth="deep")
    assert len(recs(db, run_id)) == 10
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    assert stats["reviewed"] == 0 and "額度" in stats["review_error"]


def test_incomplete_review_is_not_applied(db, settings, monkeypatch, no_fulltext):
    for i in range(30):
        add(db, i)

    def half(prompt):
        reply = second_opinion(prompt)
        return {"papers": reply["papers"][::2]}

    reviewer = FakeProvider(half)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)
    run_id = ranking.recommend(db, settings, FakeProvider(read), depth="deep")
    assert len(recs(db, run_id)) == 10
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    assert stats["reviewed"] == 0 and "6/12" in stats["review_error"]


def test_deep_resumes_after_quota(db, settings, monkeypatch, no_fulltext):
    for i in range(30):
        add(db, i)
    monkeypatch.setattr(settings.llm, "reviewer", None)
    count = itertools.count()

    def limited(prompt):
        if '"fulltext"' in prompt and next(count) >= 5:
            raise QuotaExhausted("額度用完")
        return read(prompt)

    with pytest.raises(QuotaExhausted):
        ranking.recommend(db, settings, FakeProvider(limited), depth="deep")
    done = db.one("SELECT count(*) FROM evaluations WHERE stage = 'deep'")[0]
    assert done == 5
    llm = FakeProvider(read)
    assert len(recs(db, ranking.recommend(db, settings, llm, depth="deep"))) == 10
    assert len(llm.prompts) == 20 - done


def test_daily_stays_within_its_limits(db, settings, monkeypatch, no_fulltext):
    ids = [add(db, i) for i in range(60)]
    no_fulltext.update(ids[::5])
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 10)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 8)
    monkeypatch.setattr(settings.daily, "deep", 2)
    picked = []
    for _ in range(5):
        llm = FakeProvider(read)
        run_id = ranking.recommend(db, settings, llm, depth="deep", limit=2, daily=True)
        deep = [p for p in llm.prompts if '"fulltext"' in p]
        asked = [paper for p in llm.prompts if p not in deep for paper in papers_in(p)]
        assert len(deep) <= 2 and len(asked) == 8
        rows = recs(db, run_id)
        assert len(rows) <= 2
        picked += [r["paper_id"] for r in rows]
        assert json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])["mode"] == (
            "daily"
        )
    assert picked and len(set(picked)) == len(picked)


def test_imported_pdfs_are_read_first_within_the_daily_limit(
    db, settings, monkeypatch, no_fulltext
):
    ids = [add(db, i) for i in range(40)]
    no_fulltext.update(ids)
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 0)
    monkeypatch.setattr(settings.daily, "deep", 2)

    def daily():
        llm = FakeProvider(read)
        run_id = ranking.recommend(db, settings, llm, depth="deep", limit=3, daily=True)
        texts = [p for p in llm.prompts if '"fulltext"' in p]
        return run_id, [int(re.search(r"module number (\d+)", p).group(1)) for p in texts]

    run_id, texts = daily()
    assert texts == []
    seen = [r["paper_id"] for r in recs(db, run_id)]
    # 上次進到深讀階段、因為沒有全文而沒讀的論文，現在也要能重新排入。
    tried = db.one("SELECT paper_id FROM run_candidates WHERE stage = 'deep' AND kept = 0 LIMIT 1")
    mine = {*seen[:2]} | ({tried[0]} if tried else set())
    no_fulltext.difference_update(mine)
    monkeypatch.setattr(sources, "imported", lambda db, settings: set(mine))
    _, texts = daily()
    assert set(texts) == set(seen[:2])
    _, texts = daily()
    assert set(texts) == mine - set(seen[:2])


def test_papers_lowered_by_review_do_not_block_later_days(db, settings, monkeypatch, no_fulltext):
    for i in range(60):
        add(db, i)
    seen = []

    def harsh(prompt):
        reply = second_opinion(prompt)
        for item in reply["papers"]:
            item["novelty"] = 0
            seen.append(item["id"])
        return reply

    reviewer = FakeProvider(harsh)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)
    monkeypatch.setattr(settings.daily, "min_quality", 20)
    for _ in range(4):
        before = len(seen)
        ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=2, daily=True)
        assert len(seen) > before  # 每天都有新的論文進入複查
    assert len(set(seen)) == len(seen)


def test_papers_merged_while_fetching_do_not_break_the_run(db, settings, monkeypatch):
    ids = [add(db, i) for i in range(40)]
    calls = []

    def get(db, settings, paper_id):
        assert get_paper(db, paper_id), "不該再處理已併掉的論文"
        calls.append(paper_id)
        if len(calls) == 3:
            # 前面讀過的、正在讀的和還沒讀的，都可能被併掉。
            for drop in {calls[0], paper_id, *ids[-15:]} - {ids[0]}:
                db.execute("DELETE FROM papers WHERE id = ?", (drop,))
        return FULLTEXT.format(id=paper_id)

    monkeypatch.setattr(sources, "get_fulltext", get)
    run = ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=5)
    assert len(recs(db, run)) == 5


def test_temporary_failures_are_retried_but_not_forever(db, settings, monkeypatch):
    for i in range(6):
        add(db, i)
    ranking.recommend(db, settings, FakeProvider(judge), depth="abstract", limit=1)
    calls = []

    def offline(db, settings, paper_id):
        calls.append(paper_id)
        raise sources.SourceError("連線逾時")

    monkeypatch.setattr(sources, "get_fulltext", offline)
    for _ in range(3):
        calls.clear()
        with pytest.raises(ranking.RankingError):
            ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=1)
        assert calls  # 連不上不等於沒有全文，下次還要再試。

    monkeypatch.setattr(sources, "get_fulltext", lambda db, s, pid: FULLTEXT.format(id=pid))
    ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=1)
    assert db.one("SELECT count(*) FROM evaluations WHERE stage = 'deep'")[0] > 0


def test_repeatedly_unreachable_papers_are_given_up(db, settings, monkeypatch):
    broken, *_ = [add(db, i) for i in range(8)]
    tried = []

    def get(db, settings, paper_id):
        tried.append(paper_id)
        if paper_id == broken:
            raise sources.SourceError("PDF 無法開啟")
        return FULLTEXT.format(id=paper_id)

    monkeypatch.setattr(sources, "get_fulltext", get)
    for _ in range(5):
        ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=1)
    assert tried.count(broken) == 3


def test_unreachable_papers_are_replaced_the_same_day(db, settings, monkeypatch):
    for i in range(12):
        add(db, i)
    monkeypatch.setattr(settings.daily, "min_quality", 0)
    monkeypatch.setattr(settings.daily, "deep", 2)
    calls = []

    def get(db, settings, paper_id):
        calls.append(paper_id)
        if len(calls) <= 2:
            raise sources.SourceError("連線逾時")
        return FULLTEXT.format(id=paper_id)

    monkeypatch.setattr(sources, "get_fulltext", get)
    run = ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=2, daily=True)
    assert len(calls) == 4 and len(recs(db, run)) == 2


def test_merging_into_a_recommended_paper_does_not_recommend_it_again(db, settings, monkeypatch):
    ids = [add(db, i) for i in range(6)]
    old = db.execute("INSERT INTO runs (kind, status) VALUES ('recommend', 'done')").lastrowid

    def get(db, settings, paper_id):
        # 併入這篇的另一筆紀錄，以前已經推薦過。
        if paper_id == ids[0]:
            db.execute(
                "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
                "VALUES (?, ?, 1, 'ranked', '')",
                (old, paper_id),
            )
        return FULLTEXT.format(id=paper_id)

    monkeypatch.setattr(sources, "get_fulltext", get)
    run = ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=6)
    assert ids[0] not in [row["paper_id"] for row in recs(db, run)] and recs(db, run)


def test_daily_recommends_nothing_when_quality_is_low(db, settings, monkeypatch, no_fulltext):
    for i in range(20):
        add(db, i)
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 20)
    run_id = ranking.recommend(db, settings, FakeProvider(read), depth="deep", limit=2, daily=True)
    assert recs(db, run_id) == []
    assert db.one("SELECT status FROM runs WHERE id = ?", (run_id,))[0] == "done"
    reasons = [
        r[0]
        for r in db.all("SELECT reason FROM run_candidates WHERE stage = 'select' AND kept = 0")
    ]
    assert reasons and all("推薦門檻" in r for r in reasons)


def test_condense_drops_references_and_keeps_ends():
    body = "Intro. " * 200 + "\nReferences\n" + "[1] Someone. " * 40 + "\nAppendix A\nMore limits."
    text = deep_eval.condense(body)
    assert "Someone" not in text and "More limits." in text
    short = deep_eval.condense("start " + "x" * 200_000 + " end")
    assert short.startswith("start") and short.endswith("end")
    assert len(short) <= deep_eval.MAX_CHARS + 20


def test_quotes_with_pdf_line_breaks_are_cleaned():
    text = "We show that long repre-\nsentations of\nqueries still fail often."
    evidence, ok = evaluations.check_quotes(
        ["long repre-\nsentations of\nqueries still fail"], {"fulltext": text}
    )
    assert ok
    assert evidence == [
        {"quote": "long representations of queries still fail", "source": "fulltext"}
    ]


def preprint(db, i, days=0, **fields):
    when = f"{datetime.now(UTC) - timedelta(days=days):%Y-%m-%d}"
    extra = {"pub_status": PubStatus.PREPRINT, "arxiv_id": f"2612.{i:05}", "published_at": when}
    return add(db, i, **extra, **fields)


def same_score(prompt):
    """每篇都給一樣的高分，方便檢查數量。"""
    if '"fulltext"' in prompt:
        return read(prompt) | {
            "novelty": 8,
            "extension": dict.fromkeys(abstract_eval.EXTENSION_ITEMS, 2),
        }
    extension = dict.fromkeys(abstract_eval.EXTENSION_ITEMS, 2)
    return judge(prompt, novelty=8, extension=extension, topic="retrieval")


def test_daily_recommends_every_new_paper_that_passes(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    old = [add(db, i) for i in range(20)]
    new = [preprint(db, i) for i in range(20, 29)]
    off = preprint(db, 29, off_topic=True)
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    picked = [r["paper_id"] for r in recs(db, run)]
    # 同一主題的新論文也不限篇數，較早發表的只補三篇，而且排在後面。
    assert set(picked[:9]) == set(new) and off not in picked
    assert len(picked[9:]) == 3 and set(picked[9:]) <= set(old)
    assert sum('"fulltext"' in p for p in llm.prompts) == settings.daily.deep
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run,))[0])
    assert stats["new_arxiv"] == 10 and stats["new_waiting"] == 0
    # 沒讀全文的只依摘要，引句來源要能分辨。
    kinds = {json.loads(r["evidence"])[0]["source"] for r in recs(db, run)}
    assert kinds == {"abstract", "fulltext"}

    # 隔天沒有新論文，改推較多先前收錄的。
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert len(recs(db, run)) == settings.daily.backlog_quiet
    assert json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run,))[0])["new_arxiv"] == 0


def test_daily_leaves_what_it_cannot_finish_for_tomorrow(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 0)  # 沒有名額可挪用
    monkeypatch.setattr(settings.daily, "evaluate", 6)
    add(db, 50)
    new = [preprint(db, i, days=i // 2) for i in range(10)]
    first = ranking.recommend(
        db, settings, FakeProvider(same_score), depth="deep", limit=15, daily=True
    )
    day1 = {r["paper_id"] for r in recs(db, first)}
    assert len(day1 & set(new)) == 6 and day1.isdisjoint(new[6:])  # 由新到舊
    second = ranking.recommend(
        db, settings, FakeProvider(same_score), depth="deep", limit=15, daily=True
    )
    assert set(new[6:]) <= {r["paper_id"] for r in recs(db, second)}


@pytest.mark.parametrize(
    ("five_hours", "week", "expected"), [(0.9, 0.9, 5), (0.27, 0.9, 2), (0.9, 0.24, 2), (0.1, 1, 0)]
)
def test_daily_reads_less_when_quota_is_low(
    db, settings, monkeypatch, no_fulltext, five_hours, week, expected
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    new = [preprint(db, i) for i in range(8)]
    llm = FakeProvider(same_score)
    in_four_days = datetime.now(UTC) + timedelta(days=4)
    llm.quota = lambda: [
        QuotaWindow(name="ChatGPT 5 小時", remaining=five_hours),
        QuotaWindow(name="ChatGPT 每週", remaining=week, resets_at=in_four_days),
    ]
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert sum('"fulltext"' in p for p in llm.prompts) == expected
    assert {r["paper_id"] for r in recs(db, run)} == set(new)


def test_older_waiting_papers_are_read_by_relevance(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 0)  # 沒有名額可挪用
    monkeypatch.setattr(settings.daily, "evaluate", 3)
    off = [preprint(db, i, days=10, off_topic=True) for i in range(3)]
    related = [preprint(db, i, days=12) for i in range(3, 6)]
    just_out = preprint(db, 6)
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    asked = {p["id"] for x in llm.prompts if '"fulltext"' not in x for p in papers_in(x)}
    assert just_out in asked and asked.isdisjoint(off) and len(asked & set(related)) == 2
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run,))[0])
    assert stats["new_waiting"] == 4


def test_new_papers_without_a_reading_slot_are_read_later(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "deep", 1)
    monkeypatch.setattr(settings.daily, "recommend", 1)
    first, later = [preprint(db, i) for i in range(2)]

    def deep_ids(llm):
        found = [re.search(r"module number (\d+)", p) for p in llm.prompts if '"fulltext"' in p]
        return {int(m.group(1)) for m in found}

    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=1, daily=True)
    read_first = deep_ids(llm)
    assert len(read_first) == 1 and len(recs(db, run)) == 1
    missed = ({first, later} - read_first).pop()
    rows = db.all("SELECT stage, reason FROM run_candidates WHERE paper_id = ?", (missed,))
    assert "deep" not in {r["stage"] for r in rows}
    monkeypatch.setattr(settings.daily, "recommend", 5)
    llm = FakeProvider(same_score)
    ranking.recommend(db, settings, llm, depth="deep", limit=5, daily=True)
    assert missed in deep_ids(llm)


def run_stats(db, run_id):
    return json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])


def test_backlog_keeps_its_share_on_busy_days(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "evaluate", 5)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 10)
    old = {add(db, i) for i in range(35)}
    new = {preprint(db, i) for i in range(40, 60)}
    seen = set()
    for total, evaluated in ((35, 10), (25, 10), (15, 10), (5, 5)):
        llm = FakeProvider(same_score)
        run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        asked = {p["id"] for x in llm.prompts if '"fulltext"' not in x for p in papers_in(x)}
        assert len(asked & new) == 5 and len(asked & old) == evaluated
        assert asked.isdisjoint(seen)
        seen |= asked
        backlog = run_stats(db, run)["backlog"]
        assert (backlog["total"], backlog["evaluated"]) == (total, evaluated)
    assert old <= seen


@pytest.mark.parametrize(("five_hours", "expected"), [(0.9, 40), (0.4, 15), (0.3, 0), (0.15, 0)])
def test_backlog_shrinks_before_the_users_share_is_touched(
    db, settings, monkeypatch, no_fulltext, five_hours, expected
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    for i in range(50):
        add(db, i)
    for i in range(60, 70):
        preprint(db, i)
    llm = FakeProvider(same_score)
    llm.quota = lambda: [QuotaWindow(name="ChatGPT 5 小時", remaining=five_hours)]
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    backlog = run_stats(db, run)["backlog"]
    assert backlog["evaluated"] == backlog["limit"] == expected
    assert backlog["code"] == (None if expected == 40 else "quota")


def test_resumed_run_keeps_the_backlog_it_chose(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 10)
    for i in range(30):
        add(db, i)
    with pytest.raises(QuotaExhausted):
        ranking.recommend(
            db, settings, FakeProvider(QuotaExhausted("額度用完")), depth="deep", daily=True
        )
    chosen = run_stats(db, 1)["backlog"]["picked"]
    run = ranking.recommend(db, settings, FakeProvider(same_score), depth="deep", daily=True)
    backlog = run_stats(db, run)["backlog"]
    assert run == 1 and backlog["picked"] == chosen and backlog["evaluated"] == 10


def with_quota(answer, remaining):
    llm = FakeProvider(answer)
    llm.quota = lambda: [QuotaWindow(name="ChatGPT 5 小時", remaining=remaining)]
    return llm


def abstracts_asked(llm):
    return [p["id"] for x in llm.prompts if '"fulltext"' not in x for p in papers_in(x)]


@pytest.mark.parametrize(("before", "after"), [(0.09, 1.0), (1.0, 0.4), (0.4, 1.0), (1.0, 0.09)])
def test_resumed_backlog_follows_the_current_quota(
    db, settings, monkeypatch, no_fulltext, before, after
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    for i in range(70):
        add(db, i)
    new = [preprint(db, i) for i in range(80, 90)]
    count = itertools.count()

    def limited(prompt):
        if next(count) >= (2 if before > 0.1 else 0):
            raise QuotaExhausted("額度用完")
        return same_score(prompt)

    first = with_quota(limited, before)
    with pytest.raises(QuotaExhausted):
        ranking.recommend(db, settings, first, depth="deep", limit=15, daily=True)
    saved = {row[0] for row in db.all("SELECT paper_id FROM evaluations")}
    stopped = run_stats(db, 1)["backlog"]
    assert stopped["evaluated"] == len(saved - set(new))

    second = with_quota(same_score, after)
    run = ranking.recommend(db, settings, second, depth="deep", limit=15, daily=True)
    backlog = run_stats(db, run)["backlog"]
    asked = abstracts_asked(second)
    assert run == 1 and saved.isdisjoint(asked) and len(asked) == len(set(asked))
    assert backlog["evaluated"] == backlog["limit"] == len(set(asked) | saved) - len(new)
    assert backlog["total"] == 70
    if after == 1.0:
        assert backlog["evaluated"] == 40 and backlog["code"] is None
    else:
        assert stopped["evaluated"] <= backlog["evaluated"] < 40 and backlog["code"] == "quota"


def test_backlog_progress_is_kept_when_reading_fails(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    for i in range(50):
        add(db, i)

    def broken(prompt):
        if '"fulltext"' in prompt:
            raise QuotaExhausted("額度用完")
        return same_score(prompt)

    with pytest.raises(QuotaExhausted):
        ranking.recommend(db, settings, FakeProvider(broken), depth="deep", daily=True)
    assert run_stats(db, 1)["backlog"]["evaluated"] == 40
    llm = FakeProvider(same_score)
    ranking.recommend(db, settings, llm, depth="deep", daily=True)
    assert not abstracts_asked(llm) and run_stats(db, 1)["backlog"]["evaluated"] == 40


def test_piled_up_new_papers_borrow_from_the_backlog(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 20)
    old = {add(db, i) for i in range(120)}
    new = {preprint(db, i, days=20) for i in range(200, 300)}
    daily = []
    for _ in range(3):
        llm = with_quota(same_score, 1.0)
        ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        asked = set(abstracts_asked(llm))
        daily.append((len(asked & new), len(asked & old)))
    assert daily == [(60, 10), (40, 30), (0, 40)]


def test_piled_up_papers_use_no_more_than_the_quota_allows(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    for i in range(50):
        add(db, i)
    for i in range(100, 180):
        preprint(db, i)
    # 扣掉保留給使用者、全文與平常 30 篇新論文之後，只夠再評估 15 篇。
    llm = with_quota(same_score, 0.44)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert len(abstracts_asked(llm)) == 45
    backlog = run_stats(db, run)["backlog"]
    assert backlog["limit"] == 0 and backlog["code"] == "quota"


def collected_ago(db, i, days):
    pid = preprint(db, i, days=days + 20)
    db.execute(
        "UPDATE papers SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) WHERE id = ?",
        (f"-{days} days", pid),
    )
    return pid


@pytest.mark.parametrize(
    ("collected", "evaluated", "waiting"),
    [(40, None, True), (61, None, False), (40, 6, True), (40, 8, False)],
)
def test_papers_wait_until_they_are_evaluated(db, settings, collected, evaluated, waiting):
    pid = collected_ago(db, 1, collected)
    if evaluated:
        paper = get_paper(db, pid)
        abstract_eval.evaluate_abstracts(db, settings, FakeProvider(same_score), [paper])
        db.execute(
            "UPDATE evaluations SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)",
            (f"-{evaluated} days",),
        )
    assert (pid in prefilter.candidate_pool(db, settings)) is waiting


@pytest.mark.parametrize("interrupted", [False, True])
def test_long_waiting_papers_can_be_recommended(
    db, settings, monkeypatch, no_fulltext, interrupted
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    waited = {collected_ago(db, i, days) for i, days in enumerate((10, 10, 40, 40))}
    seen, unwanted = collected_ago(db, 10, 10), collected_ago(db, 11, 10)
    old = db.execute("INSERT INTO runs (kind, status) VALUES ('recommend', 'done')").lastrowid
    db.execute(
        "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
        "VALUES (?, ?, 1, 'ranked', 'x')",
        (old, seen),
    )
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', 0)",
        (unwanted,),
    )

    def broken(prompt):
        if '"fulltext"' in prompt:
            raise QuotaExhausted("額度用完")
        return same_score(prompt)

    if interrupted:
        with pytest.raises(QuotaExhausted):
            ranking.recommend(db, settings, FakeProvider(broken), depth="deep", daily=True)
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert {r["paper_id"] for r in recs(db, run)} == waited


def test_nothing_expires_when_quota_is_out_for_days(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 20)
    for i in range(30):
        add(db, i)
    new = {preprint(db, i, days=20) for i in range(100, 250)}

    def next_day():
        for column in ("created_at", "published_at"):
            db.execute(
                f"UPDATE papers SET {column} = CASE WHEN length({column}) > 10 THEN "
                f"strftime('%Y-%m-%dT%H:%M:%SZ', {column}, '-1 day') "
                f"ELSE date({column}, '-1 day') END WHERE {column} IS NOT NULL"
            )
        for table, column in (("runs", "started_at"), ("runs", "finished_at")):
            db.execute(
                f"UPDATE {table} SET {column} = strftime('%Y-%m-%dT%H:%M:%SZ', {column}, '-1 day')"
            )

    asked = []
    for day in range(16):
        out = 3 <= day < 8
        llm = FakeProvider(QuotaExhausted("額度用完") if out else same_score)
        if out:
            with pytest.raises(QuotaExhausted):
                ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        else:
            ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
            asked += abstracts_asked(llm)
        next_day()
    assert new <= set(asked) and len(asked) == len(set(asked))


def test_saved_for_later_gets_an_analysis_but_is_not_recommended(
    db, settings, monkeypatch, no_fulltext
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    ids = [add(db, i) for i in range(80)]
    saved = set(ids[:7])
    for pid in saved:
        db.execute(
            "INSERT INTO feedback (paper_id, context, reading_state) VALUES (?, 'weekly', 'later')",
            (pid,),
        )
    preprint(db, 90)
    low = with_quota(same_score, 0.3)
    ranking.recommend(db, settings, low, depth="deep", limit=15, daily=True)
    assert saved.isdisjoint(abstracts_asked(low))
    seen = []
    for _ in range(2):
        llm = with_quota(same_score, 1.0)
        run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        asked = abstracts_asked(llm)
        assert len(asked) <= 40
        seen.append(len(saved & set(asked)))
        assert saved.isdisjoint(r["paper_id"] for r in recs(db, run))
        rows = db.all("SELECT paper_id FROM run_candidates WHERE run_id = ?", (run,))
        assert saved.isdisjoint(r["paper_id"] for r in rows)
    assert seen == [5, 2]


def test_newer_conferences_are_evaluated_first(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "backlog_evaluate", 10)
    ids = [add(db, i) for i in range(35)]
    for pid in ids[:20]:
        db.execute("UPDATE papers SET year = 2025, published_at = NULL WHERE id = ?", (pid,))
    for pid in ids[20:]:
        db.execute("UPDATE papers SET year = 2026 WHERE id = ?", (pid,))
    order = []
    for _ in range(2):
        llm = FakeProvider(same_score)
        ranking.recommend(db, settings, llm, depth="deep", daily=True)
        order.append(set(abstracts_asked(llm)))
    assert order[0] <= set(ids[20:]) and set(ids[20:]) <= order[0] | order[1]
    assert len(order[1]) == 10


def test_backlog_is_not_filled_by_one_topic():
    def ranked(order):
        return [prefilter.Ranked(pid, 1 / (i + 1), topic) for i, (pid, topic) in enumerate(order)]

    papers = [(i, "RAG") for i in range(60)] + [(i, "retrieval-augmented") for i in range(60, 90)]
    papers += [(100 + i, f"t{i % 4}") for i in range(80)] + [(200, "rare")]
    # 偏好把冷門主題排在最後，保留名額仍會選到它。
    chosen = prefilter.pick_backlog(
        ranked(papers), ranked(papers), 40, ["RAG", "retrieval-augmented"]
    )
    topics = dict(papers)
    names = ["core" if topics[p] in ("RAG", "retrieval-augmented") else topics[p] for p in chosen]
    assert len(set(chosen)) == 40 and 200 in chosen
    assert max(names.count(n) for n in set(names)) <= 10
    # 只剩一個主題時不浪費名額。
    alone = ranked([(i, "RAG") for i in range(60)])
    assert len(prefilter.pick_backlog(alone, alone, 40, ["RAG"])) == 40


def test_changing_topic_words_keeps_existing_evaluations(settings):
    def versions():
        kinds = (abstract_eval.prompt_version, deep_eval.deep_version, deep_eval.review_version)
        return [version(settings) for version in kinds]

    # 正式資料庫裡既有評估的版本。
    before = versions()
    assert before == ["abstract-aabde9a1d0", "deep-0251a018a4", "review-729cd028e3"]
    settings.topics.adjacent_terms.append("tool retrieval")
    assert versions() == before
    settings.topics.description = "Something else"
    assert not set(versions()) & set(before)
