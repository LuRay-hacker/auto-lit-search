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


def test_user_feedback_wins_over_expert(db):
    pid, _ = upsert_paper(db, preprint(), source="arxiv", external_id="a")

    def add(rater, worth, reason=None, state=None):
        db.execute(
            "INSERT INTO feedback (paper_id, context, worth_reading, reason, reading_state, rater) "
            "VALUES (?, 'calibration', ?, ?, ?, ?)",
            (pid, worth, reason, state, rater),
        )
        rows = db.all("SELECT * FROM latest_feedback")
        assert len(rows) == 1
        return tuple(rows[0][k] for k in ("rater", "worth_reading", "reason", "reading_state"))

    assert add("expert", 1, "新機制") == ("expert", 1, "新機制", None)
    # 使用者只加閱讀狀態時，判斷仍來自專家。
    assert add("user", None, state="later") == ("expert", 1, "新機制", "later")
    assert add("user", 0, "離題", "later") == ("user", 0, "離題", "later")
    assert add("expert", 1, "再次確認") == ("user", 0, "離題", "later")
    # 使用者取消判斷後，改回參考專家的標記。
    assert add("user", None) == ("expert", 1, "再次確認", None)


def test_old_feedback_belongs_to_the_user(tmp_path, monkeypatch):
    from autolit.core import db as module

    path = tmp_path / "old.sqlite"
    with monkeypatch.context() as patch:
        patch.setattr(module, "MIGRATIONS", module.MIGRATIONS[:1])
        with module.Database(path) as old:
            pid = old.execute(
                "INSERT INTO papers (title, title_key, authors, pub_status) "
                "VALUES ('t', 't', '[]', 'preprint')"
            ).lastrowid
            old.execute(
                "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', 1)",
                (pid,),
            )
    with module.Database(path) as new:
        row = new.one("SELECT * FROM latest_feedback")
        assert (row["rater"], row["worth_reading"]) == ("user", 1)


def test_wrong_identifier_does_not_merge_different_papers(db):
    a, _ = upsert_paper(db, preprint(doi="10.1/a"), source="arxiv", external_id="a")
    other = Paper(title="Another Paper", authors=["B. Lee"], arxiv_id="2401.00002")
    b, _ = upsert_paper(db, other, source="arxiv", external_id="b")
    for pid, worth in ((a, 1), (b, 0)):
        db.execute(
            "INSERT INTO feedback (paper_id, context, worth_reading) VALUES (?, 'weekly', ?)",
            (pid, worth),
        )
    # 來源把甲的 DOI 配上乙的 arXiv 編號。
    wrong = Paper(
        title="Self-RAG: Learning to Retrieve",
        authors=["Akari Asai"],
        doi="10.1/a",
        arxiv_id="2401.00002",
    )
    assert upsert_paper(db, wrong, source="openalex", external_id="W2")[0] == a
    assert (get_paper(db, a).arxiv_id, get_paper(db, b).arxiv_id) == ("2310.11511", "2401.00002")
    marks = db.all("SELECT paper_id, worth_reading FROM feedback ORDER BY paper_id")
    assert [tuple(row) for row in marks] == [(a, 1), (b, 0)]


def test_wrong_identifier_is_not_adopted_when_the_field_is_empty(db):
    a, _ = upsert_paper(db, conference(), source="acl", external_id="a")
    other = Paper(title="Another Paper", authors=["B. Lee"], arxiv_id="2401.00002")
    b, _ = upsert_paper(db, other, source="arxiv", external_id="b")
    upsert_paper(db, conference(arxiv_id="2401.00002"), source="openalex", external_id="W2")
    assert get_paper(db, a).arxiv_id is None and get_paper(db, b)


def test_new_paper_with_someone_elses_doi_is_kept(db):
    a, _ = upsert_paper(db, preprint(doi="10.1/a"), source="arxiv", external_id="a")
    new = Paper(title="Another Paper", authors=["B. Lee"], arxiv_id="2401.00002", doi="10.1/a")
    b, outcome = upsert_paper(db, new, source="openalex", external_id="W2")
    assert outcome == "inserted" and b != a
    assert (get_paper(db, a).title, get_paper(db, b).doi) == (
        "Self-RAG: Learning to Retrieve",
        None,
    )
    assert upsert_paper(db, new, source="openalex", external_id="W2") == (b, "unchanged")
