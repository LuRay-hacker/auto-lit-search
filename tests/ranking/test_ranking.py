from __future__ import annotations

import json
import re
import zlib

import numpy as np
import pytest

from autolit import ranking
from autolit.core import LLMError, Paper, PubStatus, QuotaExhausted, quote_in_text, upsert_paper
from autolit.core.llm import FakeProvider
from autolit.ranking import RankingError, abstract_eval, embedding, prefilter
from autolit.ranking.select import Candidate, score_candidates, select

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
                "reason_zh": "提出新的檢索機制。",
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
    calls = 0

    def limited(prompt):
        nonlocal calls
        calls += 1
        if calls > 1:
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
    pool = prefilter.candidate_pool(db, settings)
    assert pool == [published, fresh]
    assert old not in pool


def test_prefilter_puts_topic_first_and_uses_preference(db, settings):
    off = [add(db, i, off_topic=True) for i in range(5)]
    on = [add(db, i) for i in range(10, 15)]
    params = ranking.RankerParams()
    order = [pid for pid, _ in prefilter.rank_pool(db, settings, params, off + on)]
    assert set(order[:5]) == set(on)

    liked = on[-1]
    vector = embedding.paper_vectors(db, settings, [liked])[liked]
    params.preference = ranking.Preference(
        embedding_model=settings.embedding.model, coef=vector.tolist()
    )
    params.preference_weight = 5
    assert prefilter.rank_pool(db, settings, params, off + on)[0][0] == liked


def candidate(i, **fields):
    vector = np.zeros(64, dtype=np.float32)
    vector[i] = 1
    values = {
        "paper_id": i, "relevance": 8, "novelty": 5, "extension": 5, "topic": f"t{i}",
        "authors": [f"A{i}"], "vector": vector, "topic_similarity": 0.5,
    }  # fmt: skip
    return Candidate(**{**values, **fields})


def test_novelty_and_extension_count_equally():
    a, b, c = (
        candidate(0, novelty=9, extension=3),
        candidate(1, novelty=3, extension=9),
        candidate(2, novelty=2, extension=2),
    )
    ordered = score_candidates([c, b, a])
    assert a.score == b.score > c.score
    assert ordered[-1] is c


def test_diversity_limits(settings):
    same_topic = [candidate(i, topic="rag", novelty=10) for i in range(6)]
    same_team = [candidate(i, authors=["Lab Head", f"A{i}"], novelty=9) for i in range(6, 11)]
    others = [candidate(i, novelty=1) for i in range(11, 25)]
    result = select(score_candidates(same_topic + same_team + others), settings.funnel, 10, [])
    picked = {c.paper_id for c, _ in result.picked}
    assert len(picked) == 10 and result.relaxed == 0
    assert len(picked & set(range(6))) == 3
    assert len(picked & set(range(6, 11))) == 2


def test_limits_relax_when_candidates_run_out_but_repeats_never_return(settings):
    items = [candidate(i, topic="rag") for i in range(12)]
    result = select(score_candidates(items), settings.funnel, 10, [items[0].vector])
    picked = {c.paper_id for c, _ in result.picked}
    assert len(picked) == 10 and result.relaxed == 7
    assert 0 not in picked and "過度相似" in result.rejected[0]
    assert not picked & set(result.rejected)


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
