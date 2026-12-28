from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta

import pytest
from typer.testing import CliRunner

from autolit import cli, iterate
from autolit.core import backup, open_db, schema


def add(db, count, start=0):
    for i in range(start, start + count):
        db.execute(
            "INSERT INTO papers (title, title_key, authors, pub_status) VALUES (?, ?, '[]', 'preprint')",
            (f"T{i}", f"t{i}"),
        )


def count(settings):
    with open_db(settings) as db:
        return db.one("SELECT count(*) FROM papers")[0]


def test_rotation_keeps_seven_days_and_four_weeks(settings, db):
    add(db, 1)
    where = backup.folder(settings.db_path)
    where.mkdir(parents=True)
    # 手動備份與其他檔案都不能動。
    manual = [where.parent / "autolit-20200101.sqlite", where / "my-copy.sqlite"]
    for path in manual:
        path.write_bytes(b"keep")
    for i in range(60):
        backup.daily(settings.db_path, today=date(2026, 12, 1) + timedelta(days=i))
    names = sorted(p.name for p in where.glob("*.sqlite") if p not in manual)
    assert [n for n in names if n.startswith("daily")] == [
        f"daily-202701{day}.sqlite" for day in range(23, 30)
    ]
    # 跨年時仍依時間順序保留。
    assert [n for n in names if n.startswith("weekly")] == [
        f"weekly-2027W0{week}.sqlite" for week in range(1, 5)
    ]
    assert all(path.read_bytes() == b"keep" for path in manual)
    assert not list(where.glob("*.tmp"))


def test_backup_and_restore_while_the_page_is_open(settings, db):
    add(db, 3)
    saved = backup.daily(settings.db_path)
    assert (saved.papers, saved.schema_version) == (3, len(schema.MIGRATIONS))
    add(db, 5, start=10)
    # db 仍開著，相當於網頁正在執行。
    old = backup.restore(settings.db_path, saved.path)
    assert count(settings) == 3 and db.one("SELECT count(*) FROM papers")[0] == 3
    assert backup.check(old)[1] == 8
    add(db, 1, start=30)
    assert count(settings) == 4


def test_failed_backup_keeps_the_previous_one(settings, db, monkeypatch):
    add(db, 2)
    saved = backup.daily(settings.db_path)

    def broken(path):
        raise backup.BackupError("內容損壞")

    with monkeypatch.context() as patch:
        patch.setattr(backup, "check", broken)
        with pytest.raises(backup.BackupError):
            backup.daily(settings.db_path)
    assert backup.check(saved.path)[1] == 2
    assert not list(saved.path.parent.glob("*.tmp"))


def test_damaged_database_is_set_aside_not_deleted(settings):
    with open_db(settings) as db:
        add(db, 2)
        saved = backup.daily(settings.db_path)
    settings.db_path.write_bytes(b"not a database at all" * 500)
    aside = backup.restore(settings.db_path, saved.path)
    assert count(settings) == 2 and aside.read_bytes().startswith(b"not a database")


def test_damaged_or_newer_backups_are_refused(settings, db):
    add(db, 1)
    bad = settings.data_dir / "bad.sqlite"
    bad.write_bytes(b"x" * 5000)
    with pytest.raises(backup.BackupError):
        backup.restore(settings.db_path, bad)
    newer = backup.daily(settings.db_path).path
    with closing(sqlite3.connect(newer)) as conn:
        conn.execute("PRAGMA user_version = 999")
    with pytest.raises(backup.BackupError, match="較新"):
        backup.restore(settings.db_path, newer)
    assert count(settings) == 1


def test_database_is_saved_before_an_upgrade(settings, monkeypatch):
    with open_db(settings) as db:
        add(db, 2)
        assert not backup.available(settings.db_path)  # 新建立的不必備份
    more = [*schema.MIGRATIONS, "CREATE TABLE extra (id INTEGER);"]
    monkeypatch.setattr("autolit.core.db.MIGRATIONS", more)
    monkeypatch.setattr(backup, "MIGRATIONS", more)

    def full(*args):
        raise backup.BackupError("磁碟空間不足")

    with monkeypatch.context() as patch:
        patch.setattr(backup, "before", full)
        with pytest.raises(backup.BackupError):
            open_db(settings)
    with open_db(settings) as db:
        assert db.one("SELECT count(*) FROM extra")[0] == 0
    (saved,) = backup.available(settings.db_path)
    assert (saved.kind, saved.schema_version, saved.papers) == ("upgrade", len(more) - 1, 2)
    # 舊版的備份還原後會自動升級。
    backup.restore(settings.db_path, saved.path)
    assert count(settings) == 2


def test_recover_command(settings, monkeypatch):
    monkeypatch.setenv("AUTOLIT_DATA_DIR", str(settings.data_dir))
    with open_db(settings) as db:
        add(db, 2)
    run = CliRunner().invoke
    assert "還沒有自動備份" in run(cli.app, ["recover"]).output
    assert run(cli.app, ["backup"]).exit_code == 0
    with open_db(settings) as db:
        add(db, 4, start=10)
    assert "2 篇論文" in run(cli.app, ["recover"]).output
    with iterate.exclusive(settings):
        assert run(cli.app, ["recover", "latest"]).exit_code != 0
    assert count(settings) == 6
    done = run(cli.app, ["recover", "latest"])
    assert done.exit_code == 0 and "還原前的內容" in done.output and count(settings) == 2
    state = settings.data_dir / "cache" / "fetch_state.json"
    state.parent.mkdir(exist_ok=True)
    state.write_text('{"arxiv": "2026-12-28", "eccv": "2026-12-01"}', encoding="utf-8")
    with open_db(settings) as db:
        db.execute("INSERT INTO runs (kind, started_at) VALUES ('daily', '2026-12-20T00:00:00Z')")
    assert run(cli.app, ["backup"]).exit_code == 0
    assert run(cli.app, ["recover", "latest"]).exit_code == 0
    assert json.loads(state.read_text(encoding="utf-8")) == {
        "arxiv": "2026-12-20",
        "eccv": "2026-12-01",
    }
    assert run(cli.app, ["recover", "nothing.sqlite"]).exit_code != 0
