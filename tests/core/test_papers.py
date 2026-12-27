from __future__ import annotations

import pytest

from autolit.core import Paper, PubStatus, get_paper, upsert_paper


def preprint(**extra):
    base = dict(
        title="Self-RAG: Learning to Retrieve",
        authors=["Akari Asai", "Zeqiu Wu"],
        arxiv_id="2310.11511v2",
        abstract="An abstract.",
    )
    return Paper(**{**base, **extra})


def conference(**extra):
    base = dict(
        title="Self-RAG: Learning to Retrieve",
        authors=["Asai, Akari"],
        acl_id="2024.acl-long.1",
        doi="https://doi.org/10.18653/V1/2024.acl-long.1",
        venue="ACL",
        year=2024,
        pub_status="published",
        pub_evidence="ACL Anthology",
    )
    return Paper(**{**base, **extra})


def count(db, table="papers"):
    return db.one(f"SELECT count(*) FROM {table}")[0]


def test_preprint_and_conference_merge(db):
    first, outcome = upsert_paper(db, preprint(), source="arxiv", external_id="2310.11511")
    assert outcome == "inserted"
    second, outcome = upsert_paper(db, conference(), source="acl", external_id="x")
    assert (second, outcome, count(db)) == (first, "updated", 1)
    paper = get_paper(db, first)
    assert paper.pub_status is PubStatus.PUBLISHED
    assert (paper.venue, paper.arxiv_id, paper.abstract) == ("ACL", "2310.11511", "An abstract.")


def test_repeat_is_unchanged_and_status_never_downgrades(db):
    upsert_paper(db, conference(), source="acl", external_id="x")
    pid, _ = upsert_paper(db, preprint(), source="arxiv", external_id="a")
    _, outcome = upsert_paper(db, preprint(), source="arxiv", external_id="a")
    assert outcome == "unchanged"
    assert get_paper(db, pid).pub_status is PubStatus.PUBLISHED


def test_conflicting_ids_stay_separate(db):
    upsert_paper(db, preprint(), source="arxiv", external_id="a")
    upsert_paper(db, preprint(arxiv_id="2401.00001"), source="arxiv", external_id="b")
    assert count(db) == 2


def test_later_evidence_joins_two_rows_and_keeps_feedback(db):
    a, _ = upsert_paper(db, preprint(), source="arxiv", external_id="a")
    b, _ = upsert_paper(db, conference(title="Renamed Final Title"), source="acl", external_id="x")
    assert a != b
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', 1)", (b,)
    )
    link = Paper(
        title="Renamed Final Title",
        authors=["Akari Asai"],
        arxiv_id="2310.11511",
        doi="10.18653/v1/2024.acl-long.1",
        openalex_id="W1",
    )
    kept, _ = upsert_paper(db, link, source="openalex", external_id="W1")
    assert (kept, count(db), count(db, "paper_sources")) == (a, 1, 3)
    assert db.one("SELECT paper_id FROM latest_feedback")[0] == a
    paper = get_paper(db, a)
    assert (paper.acl_id, paper.venue, paper.openalex_id) == ("2024.acl-long.1", "ACL", "W1")


def test_full_text_index_follows_updates(db):
    pid, _ = upsert_paper(db, preprint(abstract=None), source="arxiv", external_id="a")
    upsert_paper(db, preprint(abstract="Uses reranking."), source="arxiv", external_id="a")
    rows = db.all("SELECT rowid FROM papers_fts WHERE papers_fts MATCH 'reranking'")
    assert [r[0] for r in rows] == [pid]


def test_arxiv_doi_is_not_a_publication_and_bad_links_are_dropped():
    paper = Paper(title="T", doi="10.48550/arXiv.2310.11511", landing_url="javascript:alert(1)")
    assert (paper.doi, paper.arxiv_id, paper.landing_url) == (None, "2310.11511", None)


def test_failed_transaction_rolls_back(db):
    with pytest.raises(RuntimeError), db.tx():
        upsert_paper(db, preprint(), source="arxiv", external_id="a")
        raise RuntimeError
    assert count(db) == 0
