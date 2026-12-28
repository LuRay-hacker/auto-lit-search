"""SQLite 連線、交易與 migration。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from autolit.core import backup
from autolit.core.schema import MIGRATIONS
from autolit.core.settings import Settings


class Database:
    """單一連線。每個執行緒或網頁請求各開一個，不要共用。"""

    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # FastAPI 可能在不同執行緒開啟與關閉同一個請求的連線。
        self.conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._path = None if path == ":memory:" else Path(path)
        self._migrate()

    def _version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def _migrate(self) -> None:
        if self._version() > len(MIGRATIONS):
            raise RuntimeError("資料庫由較新的程式建立，請先更新程式。")
        if self._path and 0 < self._version() < len(MIGRATIONS):
            # 備份失敗就不升級，避免升級出錯時無法復原。
            backup.before(self._path, "upgrade")
        while self._version() < len(MIGRATIONS):
            with self.tx():
                # 取得寫入鎖後再確認一次，避免兩個程式同時升級。
                version = self._version()
                if version >= len(MIGRATIONS):
                    return
                for statement in _statements(MIGRATIONS[version]):
                    self.conn.execute(statement)
                self.conn.execute(f"PRAGMA user_version = {version + 1}")

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """寫入交易。已在交易中時沿用外層交易。"""
        if self.conn.in_transaction:
            yield self.conn
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    def execute(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def all(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, params).fetchone()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _statements(script: str) -> Iterator[str]:
    """切開 SQL。executescript 會自動提交，無法放進交易。"""
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer
            buffer = ""
    if buffer.strip():
        raise ValueError("migration 結尾缺少分號")


def open_db(settings: Settings) -> Database:
    return Database(settings.db_path)
