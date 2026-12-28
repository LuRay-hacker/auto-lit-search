from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from autolit.core import Paper, PubStatus, open_db, schema, upsert_paper

TODAY = datetime.now(UTC).date()


def collect(db, i, *, source="paperlists", published=False, **fields):
    paper = Paper(
        title=f"Paper about retrieval number {i}",
        authors=[f"Author{i}"],
        abstract="a",
        pub_status=PubStatus.PUBLISHED if published else PubStatus.PREPRINT,
        **fields,
    )
    pid, _ = upsert_paper(db, paper, source=source, external_id=str(i))
    return db.one("SELECT backlog FROM papers WHERE id = ?", (pid,))[0]


@pytest.mark.parametrize(("days", "backlog"), [(1, 0), (30, 0), (31, 1), (400, 1)])
@pytest.mark.parametrize("published", [False, True])
def test_recently_released_papers_are_new(db, days, backlog, published):
    day = TODAY - timedelta(days=days)
    db.execute(
        "INSERT INTO editions VALUES ('paperlists', 'SIGIR X', ?, '1970-01-01T00:00:00Z')",
        (day.year,),
    )
    fields = {"venue": "SIGIR X", "year": day.year} if published else {}
    assert collect(db, 1, published=published, published_at=day, **fields) == backlog


def test_new_conference_list_is_new_but_later_additions_are_not(db):
    listed = {"published": True, "venue": "ICLR X", "year": TODAY.year}
    assert [collect(db, i, **listed) for i in range(3)] == [0, 0, 0]
    db.execute("UPDATE editions SET first_seen = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-20 days')")
    assert collect(db, 5, **listed) == 1
    # 太早的年份不算剛公布，例如新增會議時補抓的。
    assert collect(db, 6, published=True, venue="COLM X", year=TODAY.year - 2) == 1
    # 期刊整年陸續刊登。
    db.execute("INSERT INTO editions VALUES ('acl', 'TACL 1', ?, '1970-01-01')", (TODAY.year,))
    assert collect(db, 7, source="acl", published=True, venue="TACL 1", year=TODAY.year) == 0


def test_zone_does_not_change_after_publication(db):
    day = TODAY - timedelta(days=3)
    assert collect(db, 1, source="arxiv", published_at=day, arxiv_id="2601.00001") == 0
    db.execute("INSERT INTO editions VALUES ('acl', 'ACL X', ?, '1970-01-01')", (TODAY.year,))
    fields = {"venue": "ACL X", "year": TODAY.year, "arxiv_id": "2601.00001"}
    assert collect(db, 1, source="acl", published=True, **fields) == 0
    assert db.one("SELECT count(*) FROM papers")[0] == 1


def test_existing_papers_are_sorted_by_the_same_rule(settings, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr("autolit.core.db.MIGRATIONS", schema.MIGRATIONS[:4])
        open_db(settings).close()
    rows = [
        ("old conference", "published", None, 1),
        ("recent journal", "published", "2026-12-20", 0),
        ("recent preprint", "preprint", "2026-12-01", 0),
        ("early preprint", "preprint", "2026-10-01", 1),
        ("undated preprint", "preprint", None, 0),
    ]
    with closing(sqlite3.connect(settings.db_path)) as conn, conn:
        for i, (title, status, day, _) in enumerate(rows, start=1):
            conn.execute(
                "INSERT INTO papers (id, title, title_key, authors, pub_status, venue, year, "
                "published_at, created_at) VALUES (?, ?, ?, '[]', ?, 'ICLR 2026', 2026, ?, "
                "'2026-12-28T00:00:00Z')",
                (i, title, title, status, day),
            )
            conn.execute(
                "INSERT INTO paper_sources (source, external_id, paper_id) VALUES ('s', ?, ?)",
                (str(i), i),
            )
    with open_db(settings) as db:
        assert [r[0] for r in db.all("SELECT backlog FROM papers ORDER BY id")] == [
            backlog for *_, backlog in rows
        ]
        assert tuple(db.one("SELECT * FROM editions")) == (
            "s", "ICLR 2026", 2026, "1970-01-01T00:00:00Z",
        )  # fmt: skip
