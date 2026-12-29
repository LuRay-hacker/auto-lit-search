from __future__ import annotations

import contextlib
import itertools
import json
import re
import zlib
from collections import Counter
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
    budget,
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
    assert pool == [published, old, fresh, unmarked, late]
    # 太早的預印本屬於舊論文庫，不算每日新論文。
    assert prefilter.new_papers(db, settings, pool) == [fresh, late]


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
    ids = [preprint(db, i) for i in range(60)]
    no_fulltext.update(ids[::5])
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 10)
    monkeypatch.setattr(settings.daily, "evaluate", 8)
    monkeypatch.setattr(settings.daily, "evaluate_most", 8)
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
        preprint(db, i)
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
        preprint(db, i)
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
        preprint(db, i)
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
    for i in range(20):
        add(db, i)  # 舊論文不進每日推薦
    new = [preprint(db, i) for i in range(20, 29)]
    preprint(db, 29, off_topic=True)
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    picked = [r["paper_id"] for r in recs(db, run)]
    # 同一主題的新論文也不限篇數。
    assert set(picked) == set(new)
    assert sum('"fulltext"' in p for p in llm.prompts) == settings.daily.deep
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run,))[0])
    assert stats["new_arxiv"] == 10 and stats["new_waiting"] == 0
    # 沒讀全文的只依摘要，引句來源要能分辨。
    kinds = {json.loads(r["evidence"])[0]["source"] for r in recs(db, run)}
    assert kinds == {"abstract", "fulltext"}

    # 隔天沒有新論文，就不推薦，也不耗額度。
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert recs(db, run) == [] and llm.prompts == []
    assert db.one("SELECT status FROM runs WHERE id = ?", (run,))[0] == "done"
    assert run_stats(db, run)["new_arxiv"] == 0


def reason_counts(db, run):
    rows = db.all("SELECT reason FROM run_candidates WHERE run_id = ? AND kept = 0", (run,))
    return Counter(r["reason"] for r in rows)


@pytest.mark.parametrize("depth", ["abstract", "deep"])
def test_daily_records_which_papers_only_lacked_a_slot(
    db, settings, monkeypatch, no_fulltext, depth
):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    new = [preprint(db, i) for i in range(20)]
    weak = [preprint(db, i) for i in range(20, 23)]

    def score(prompt):
        reply = same_score(prompt)
        for item in reply.get("papers", []):
            if item["id"] in weak:
                item["novelty"] = 1
        return reply

    llm = FakeProvider(score)
    run = ranking.recommend(db, settings, llm, depth=depth, limit=15, daily=True)
    picked = {r["paper_id"] for r in recs(db, run)}
    left = [r["paper_id"] for r in pipeline.over_limit(db, [run])]
    assert len(picked) == 15 and len(left) == 5
    assert picked | set(left) == set(new) and picked.isdisjoint(left)
    # 分數不足的另有原因。
    counts = reason_counts(db, run)
    assert counts[pipeline.SLOTS_FULL] == 5
    assert sum(n for why, n in counts.items() if "未達每日推薦門檻" in why) == 3
    # 隔天有名額就會推薦。
    again = ranking.recommend(db, settings, llm, depth=depth, limit=15, daily=True)
    assert {r["paper_id"] for r in recs(db, again)} == set(left)
    assert pipeline.over_limit(db, [run, again]) == []


@pytest.mark.parametrize("problem", [None, "error", "missing"])
def test_daily_reviews_more_when_the_review_rejects_some(
    db, settings, monkeypatch, no_fulltext, problem
):
    """複查刷掉幾篇時，由其他達標的遞補，不會空著名額卻說名額已滿。"""
    new = [preprint(db, i) for i in range(25)]
    seen = []

    def strict(prompt):
        extra = len(seen) >= 15
        if problem == "error" and extra:
            raise LLMError("沒有回應")
        reply = second_opinion(prompt)
        for item in reply["papers"]:
            seen.append(item["id"])
            low = seen.index(item["id"]) < 4
            points = 0 if low else 2
            item["novelty"] = 5 * points
            item["extension"] = dict.fromkeys(abstract_eval.EXTENSION_ITEMS, points)
        if problem == "missing" and extra and len(reply["papers"]) > 1:
            reply["papers"] = reply["papers"][1:]
        return reply

    reviewer = FakeProvider(strict)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)
    run = ranking.recommend(
        db, settings, FakeProvider(same_score), depth="deep", limit=15, daily=True
    )
    picked = {r["paper_id"] for r in recs(db, run)}
    left = [r["paper_id"] for r in pipeline.over_limit(db, [run])]
    stats = run_stats(db, run)
    assert "review_error" not in stats
    if problem == "error":
        # 已完成的結果保留，並記下原因與還沒複查的篇數。
        assert len(picked) == 11 and left == []
        assert stats["reviewed"] == 15 and stats["review_waiting"] == 10
        assert "沒有回應" in stats["review_more_error"] and stats["review_more_code"] == "model"
        assert picked == set(seen[4:15])
    else:
        # 漏回的那一篇由下一篇遞補。
        extra = 5 if problem else 4
        assert len(picked) == 15 and len(seen) == len(set(seen)) == 15 + extra
        assert len(left) == 25 - 19 and "review_waiting" not in stats
        assert set(left) == set(new) - set(seen) or problem


def test_daily_reviews_have_a_limit(db, settings, monkeypatch, no_fulltext):
    """複查全部不通過時，一天最多送 30 篇，隔天從還沒複查的繼續。"""
    new = [preprint(db, i) for i in range(45)]
    monkeypatch.setattr(settings.daily, "evaluate", 60)
    seen = []

    def reject(prompt):
        reply = second_opinion(prompt)
        for item in reply["papers"]:
            seen.append(item["id"])
            item |= {"novelty": 0, "extension": dict.fromkeys(abstract_eval.EXTENSION_ITEMS, 0)}
        return reply

    reviewer = FakeProvider(reject)
    reviewer.name = "reviewer"
    monkeypatch.setattr(ranking, "get_llm", lambda settings, role: reviewer)

    def recommend():
        return ranking.recommend(
            db, settings, FakeProvider(same_score), depth="deep", limit=15, daily=True
        )

    run = recommend()
    assert recs(db, run) == [] and len(seen) == len(set(seen)) == 30
    assert run_stats(db, run)["review_waiting"] == 15
    assert pipeline.over_limit(db, [run]) == []
    assert reason_counts(db, run)["深讀排名未進複查名單"] == 15
    db.execute("UPDATE evaluations SET created_at = datetime(created_at, '-1 day')")
    recommend()
    assert len(seen) == 45 and set(seen) == set(new)


def test_daily_leaves_what_it_cannot_finish_for_tomorrow(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "evaluate_most", 6)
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
    monkeypatch.setattr(settings.daily, "evaluate_most", 3)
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


def with_quota(answer, remaining):
    llm = FakeProvider(answer)
    llm.quota = lambda: [QuotaWindow(name="ChatGPT 5 小時", remaining=remaining)]
    return llm


def abstracts_asked(llm):
    return [p["id"] for x in llm.prompts if '"fulltext"' not in x for p in papers_in(x)]


def test_piled_up_new_papers_are_cleared_faster(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    monkeypatch.setattr(settings.daily, "min_quality", 20)
    for i in range(150):
        preprint(db, i, days=20)
    # 額度只夠一部分時，扣掉保留給使用者、全文與平常 30 篇之後，再多評估 15 篇。
    for remaining, count in ((0.44, 45), (1.0, 60), (0.3, 30)):
        llm = with_quota(same_score, remaining)
        ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        assert len(abstracts_asked(llm)) == count


def test_new_conference_list_is_spread_over_days(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    for i in range(130):
        add(db, i, venue="ICLR 2027", year=2027)
    db.execute("UPDATE papers SET backlog = 0")
    counts = []
    for _ in range(4):
        llm = FakeProvider(same_score)
        run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
        counts.append((len(abstracts_asked(llm)), len(recs(db, run))))
    assert counts == [(60, 15), (60, 15), (10, 15), (0, 15)]


def test_new_papers_like_recent_ones_are_still_evaluated(db, settings, monkeypatch, no_fulltext):
    monkeypatch.setattr(settings.llm, "reviewer", None)
    first = [preprint(db, i) for i in range(10, 14)][0]
    ranking.recommend(db, settings, FakeProvider(same_score), depth="deep", limit=15, daily=True)
    copy = preprint(db, 2, title="Retrieval-augmented generation method 1 again")
    db.execute("UPDATE papers SET abstract = (SELECT abstract FROM papers WHERE id = ?)", (first,))
    monkeypatch.setattr("autolit.ranking.pipeline._RECENT_SIMILARITY", 0.5)
    llm = FakeProvider(same_score)
    run = ranking.recommend(db, settings, llm, depth="deep", limit=15, daily=True)
    assert abstracts_asked(llm) == [copy] and recs(db, run) == []


def old_paper(db, i, year=2026, **fields):
    pid = add(db, i, year=year, **fields)
    db.execute("UPDATE papers SET backlog = 1 WHERE id = ?", (pid,))
    return pid


def test_backlog_finishes_and_then_uses_no_quota(db, settings, monkeypatch):
    monkeypatch.setattr(settings.backlog, "daily", 25)
    monkeypatch.setattr(settings.backlog, "batch", 10)
    last_year = {old_paper(db, i, 2025) for i in range(20)}
    this_year = {old_paper(db, i) for i in range(20, 40)}
    saved = old_paper(db, 41, 2025)
    db.execute(
        "INSERT INTO feedback (paper_id, context, reading_state) VALUES (?, 'weekly', 'later')",
        (saved,),
    )
    preprint(db, 90)  # 新論文由每日推薦處理
    state = ranking.backlog.progress(db, settings, "fake")
    assert (state["remaining"], state["days_left"]) == (41, 1)
    days = []
    for _ in range(3):
        asked = []
        for _ in range(4):
            llm = FakeProvider(same_score)
            result = ranking.backlog.evaluate(db, settings, llm)
            assert result == {"evaluated": len(abstracts_asked(llm)), "limit": 25, "code": None}
            asked += abstracts_asked(llm)
        days.append(asked)
        db.execute(
            "UPDATE evaluations SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', created_at, "
            "'-1 day')"
        )
    assert [len(asked) for asked in days] == [25, 16, 0]
    # 稍後讀的最先，接著是較新的年份。
    assert days[0][0] == saved or saved in days[0][:10]
    assert this_year <= set(days[0]) and set(days[1]) <= last_year
    state = ranking.backlog.progress(db, settings, "fake")
    assert state == {
        "remaining": 0, "evaluated": 0, "limit": 0, "days_left": 0, "finish_on": None,
    }  # fmt: skip


def windows(five_hours, week, days):
    return [
        QuotaWindow(name="ChatGPT 5 小時", remaining=five_hours),
        QuotaWindow(
            name="ChatGPT 每週", remaining=week, resets_at=datetime.now(UTC) + timedelta(days=days)
        ),
    ]


@pytest.mark.parametrize(
    ("five_hours", "week", "count"), [(1, 0.99, 50), (0.24, 0.99, 20), (1, 0.21, 0), (0.2, 0.99, 0)]
)
def test_backlog_leaves_quota_for_the_user(db, settings, five_hours, week, count):
    for i in range(60):
        old_paper(db, i)
    llm = FakeProvider(same_score)
    llm.quota = lambda: windows(five_hours, week, 6.9)
    result = ranking.backlog.evaluate(db, settings, llm)
    assert len(abstracts_asked(llm)) == result["evaluated"] == count
    assert result["code"] == (None if count == 50 else "quota")


def fast_windows(now, five_hours, week, hours, days):
    return [
        QuotaWindow(
            name="ChatGPT 5 小時", remaining=five_hours, resets_at=now + timedelta(hours=hours)
        ),
        QuotaWindow(name="ChatGPT 每週", remaining=week, resets_at=now + timedelta(days=days)),
    ]


def test_fast_backlog_uses_everything_but_the_share_of_new_papers(settings):
    settings.backlog.fast = True
    noon = datetime(2026, 12, 29, 12).astimezone()
    llm = FakeProvider({})

    def share(five_hours, week, *, now=noon, hours=4, days=6.9):
        llm.quota = lambda: fast_windows(now, five_hours, week, hours, days)
        return budget.fast_share(settings, llm, 5000, now)

    # 每週留 10% 和之後 7 天的新論文：60 篇摘要與 5 篇全文，一天 4.75%。
    assert share(1, 0.96)["week"] == int((0.96 - 0.1 - 7 * 0.0475) / 0.0005 + 1e-9)
    assert share(1, 0.96)["count"] == 450  # 5 小時額度只留 10%
    # 最後一天沒有新論文要留，可以用到只剩 10%。
    assert share(1, 0.3, days=0.5)["week"] == 400
    assert share(1, 0.43)["week"] == 0
    # 清晨 5 點前不會重置的 5 小時額度，要留給明天的新論文。
    night = noon + timedelta(hours=14)
    assert share(1, 0.9, now=night, hours=2)["count"] == 450
    assert share(1, 0.9, now=night, hours=4)["count"] == 315
    finish = share(1, 0.96)["finish"]
    assert noon + timedelta(days=7) < finish < noon + timedelta(days=60)


def test_fast_backlog_never_blocks_new_papers(settings):
    """用真正的分配方式走一週，每天的新論文都要做得完，舊論文會把其餘額度用掉。"""
    settings.backlog.fast = True
    start = datetime(2026, 12, 29, 12, 30).astimezone()
    reset, week, old = start + timedelta(days=7), 0.96, 0
    llm = FakeProvider({})
    for hour in range(0, 7 * 24, 5):
        now = start + timedelta(hours=hour)
        if hour and now.hour in range(5, 10):
            assert week - 0.1 >= 0.0475 - 1e-9
            week -= 0.0475
        llm.quota = lambda now=now, week=week: fast_windows(
            now, 1, week, 5, (reset - now).total_seconds() / 86400
        )
        count = budget.fast_share(settings, llm, 9000, now)["count"]
        week -= count * 0.0005
        old += count
    assert old > 1000 and 0.1 <= week < 0.16


def test_fast_backlog_reports_when_it_will_finish(db, settings):
    settings.backlog.fast = True
    for i in range(60):
        old_paper(db, i)
    llm = FakeProvider(same_score)
    llm.quota = lambda: fast_windows(datetime.now(UTC), 1, 0.9, 4, 6)
    result = ranking.backlog.evaluate(db, settings, llm)
    assert result["evaluated"] == 50 and result["code"] is None
    state = ranking.backlog.progress(db, settings, "fake", result["limit"], result["finish_on"])
    assert state["finish_on"] == result["finish_on"] and state["days_left"] in (0, 1)
    # 5 小時額度用完只是暫停，不算異常；每週用完才算。
    llm.quota = lambda: fast_windows(datetime.now(UTC), 0.1, 0.9, 4, 6)
    result = ranking.backlog.evaluate(db, settings, llm)
    assert (result["evaluated"], result["code"]) == (0, None)
    llm.quota = lambda: fast_windows(datetime.now(UTC), 1, 0.2, 4, 6)
    assert ranking.backlog.evaluate(db, settings, llm)["code"] == "quota"


def test_new_papers_still_get_full_text_while_going_fast(db, settings):
    assert budget.leave(db, settings, "fake") == budget.LEAVE
    settings.backlog.fast, settings.llm.primary = True, "fake"
    assert budget.leave(db, settings, "fake") == budget.LEAVE  # 已經看完
    ranking.backlog.evaluate(db, settings, FakeProvider(same_score), None)
    old_paper(db, 1)
    ranking.backlog.evaluate(db, settings, FakeProvider(same_score), None)
    assert budget.leave(db, settings, "fake") == 0.1
    assert budget.leave(db, settings, "antigravity") == budget.LEAVE


@pytest.mark.parametrize("own", [0, 0.03, 0.05, 0.07])
def test_old_papers_never_take_the_quota_of_new_ones(db, settings, monkeypatch, own):
    """用真正的分配方式走三週。own 是使用者自己每天用掉的每週額度。"""
    used = {"abstract": 0, "deep": 0}
    abstract, deep = 0.00045, 0.003  # 實測的單篇用量
    monkeypatch.setattr(
        budget,
        "_used",
        lambda *a: used["abstract"] * 0.0005 + used["deep"] * 0.0035,
    )
    start = datetime(2027, 1, 4, 0, 0, tzinfo=UTC)
    remaining, total = 1.0, 0
    llm = FakeProvider({})
    for day in range(21):
        if day % 7 == 0:
            remaining, used = 1.0, {"abstract": 0, "deep": 0}
        now = start + timedelta(days=day)
        reset = start + timedelta(days=day - day % 7 + 7)
        # 早上先處理新論文，全部都要做得完。
        busy = 60 if day == 9 else 30
        remaining -= busy * abstract + 5 * deep
        used["abstract"] += busy
        used["deep"] += 5
        done = 0
        for hour in range(1, 13):
            llm.quota = lambda left=remaining, at=reset: [
                QuotaWindow(name="ChatGPT 每週", remaining=left, resets_at=at)
            ]
            share = budget.old_papers_today(db, settings, llm, done, now + timedelta(hours=hour))
            batch = max(0, min(50, 140 - done, share - done))
            done += batch
            used["abstract"] += batch
            remaining -= batch * abstract + own / 12
        total += done
        # 之後幾天的新論文與使用者的額度都還在，而且系統一週不超過一半。
        assert remaining >= 0.2 + (6 - day % 7) * (30 * abstract + 5 * deep)
        assert used["abstract"] * abstract + used["deep"] * deep <= 0.5
    assert total > (900 if own < 0.06 else 0)


def test_early_in_the_week_last_weeks_own_use_is_reserved(db, settings):
    now = datetime.now(UTC)
    reset = now + timedelta(days=6.5)
    window = QuotaWindow(name="ChatGPT 每週", remaining=1.0, resets_at=reset)
    llm = FakeProvider({})
    llm.quota = lambda: [window]
    calm = budget.old_papers_today(db, settings, llm, 0, now)
    # 上一週最後一次記錄剩 30%，系統當時只用掉一點，其餘都是使用者用的。
    quota = {
        "provider": "fake",
        "window": "ChatGPT 每週",
        "remaining": 0.3,
        "resets_at": (reset - timedelta(days=7)).isoformat(),
    }
    at = f"{now - timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}"
    db.execute(
        "INSERT INTO runs (kind, status, stats) VALUES ('daily', 'done', ?)",
        (json.dumps({"status": {"updated_at": at, "quota": [quota]}}),),
    )
    busy = budget.old_papers_today(db, settings, llm, 0, now)
    assert calm > 50 and busy == 0
    # 幾天後改看這一週的實際用量。
    window.resets_at = now + timedelta(days=3.5)
    assert budget.old_papers_today(db, settings, llm, 0, now) > 50


def test_backlog_keeps_what_was_done_when_quota_runs_out(db, settings):
    ids = [old_paper(db, i) for i in range(45)]
    count = itertools.count()

    def limited(prompt):
        if next(count) >= 2:
            raise QuotaExhausted("額度用完")
        return same_score(prompt)

    result = ranking.backlog.evaluate(db, settings, FakeProvider(limited))
    saved = db.one("SELECT count(*) FROM evaluations")[0]
    assert (result["evaluated"], result["code"]) == (saved, "quota") and saved == 20
    llm = FakeProvider(same_score)
    assert ranking.backlog.evaluate(db, settings, llm)["evaluated"] == len(ids) - saved


def test_backlog_gives_up_on_papers_that_never_get_an_answer(db, settings):
    ids = [old_paper(db, i) for i in range(5)]

    def skips_one(prompt):
        reply = same_score(prompt)
        reply["papers"] = [p for p in reply["papers"] if p["id"] != ids[0]]
        return reply

    ranking.backlog.evaluate(db, settings, FakeProvider(skips_one))
    db.execute("UPDATE evaluation_failures SET last_on = date(last_on, '-1 day')")
    assert ranking.backlog.waiting(db, "fake") == ids[:1]  # 只剩這一篇時也要能停下來
    for _ in range(2):
        for _ in range(2):  # 同一天只試一次
            llm = FakeProvider(skips_one)
            with contextlib.suppress(LLMError):
                ranking.backlog.evaluate(db, settings, llm)
        assert llm.prompts == []
        db.execute("UPDATE evaluation_failures SET last_on = date(last_on, '-1 day')")
    assert ranking.backlog.waiting(db, "fake") == []


def test_model_outage_is_not_blamed_on_the_papers(db, settings):
    ids = [old_paper(db, i) for i in range(70)]
    ranking.backlog.evaluate(db, settings, FakeProvider(same_score))
    left = ranking.backlog.waiting(db, "fake")
    assert len(left) == len(ids) - 50
    for _ in range(5):
        for _ in range(3):
            with pytest.raises(LLMError):
                ranking.backlog.evaluate(db, settings, FakeProvider(LLMError("沒有回應")))
        db.execute("UPDATE evaluations SET created_at = datetime(created_at, '-1 day')")
    assert ranking.backlog.waiting(db, "fake") == left
    assert db.one("SELECT count(*) FROM evaluation_failures")[0] == 0


def test_paper_that_breaks_its_batch_is_found(db, settings):
    ids = [old_paper(db, i) for i in range(5)]
    known = get_paper(db, add(db, 9))
    abstract_eval.evaluate_abstracts(db, settings, FakeProvider(same_score), [known])

    def breaks(prompt):
        if ids[0] in [p["id"] for p in papers_in(prompt)]:
            raise LLMError("模型拒絕回答")
        return same_score(prompt)

    result = ranking.backlog.evaluate(db, settings, FakeProvider(breaks))
    assert ranking.backlog.waiting(db, "fake") == ids[:1] and result["evaluated"] == 4
    assert db.one("SELECT paper_id, tries FROM evaluation_failures")[:] == (ids[0], 1)


def test_new_model_reuses_old_scores_on_its_own_scale(db, settings):
    papers = [get_paper(db, add(db, i)) for i in range(120)]
    old = FakeProvider(lambda prompt: judge(prompt, novelty=8))
    abstract_eval.evaluate_abstracts(db, settings, old, papers[:110])
    new = FakeProvider(lambda prompt: judge(prompt, novelty=6))
    new.model = "fake-2"
    results = abstract_eval.evaluate_abstracts(db, settings, new, papers)
    # 只重評 30 篇來換算尺度，其餘沿用。
    assert len(abstracts_asked(new)) == 40 and len(results) == 120
    assert {r["novelty"] for r in results.values()} == {6}
    again = FakeProvider(same_score)
    again.model = "fake-2"
    abstract_eval.evaluate_abstracts(db, settings, again, papers)
    assert again.prompts == []


def collected_ago(db, i, days):
    pid = preprint(db, i, days=days + 20)
    db.execute(
        "UPDATE papers SET backlog = 0, created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) "
        "WHERE id = ?",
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
    new = {preprint(db, i, days=20) for i in range(100, 400)}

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
