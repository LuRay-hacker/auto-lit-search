"""資料庫的自動備份、輪替與還原。

自動備份放在 data/backup/auto/，只清理這個資料夾裡符合命名規則的檔案；
data/backup/ 的其他檔案是手動備份，程式不會刪除。
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

from autolit.core.day import day_of
from autolit.core.schema import MIGRATIONS

# 種類與保留份數。
KEEP = {"daily": 7, "weekly": 4, "upgrade": 3, "before-restore": 3}
_NAME = re.compile(r"(daily|weekly|upgrade|before-restore)-[0-9A-Za-z-]+\.sqlite")


class BackupError(RuntimeError):
    """備份或還原失敗。"""

    code = "storage"


class Backup(BaseModel):
    path: Path
    kind: str
    created_at: datetime
    papers: int
    schema_version: int


def folder(db_path: Path) -> Path:
    return db_path.parent / "backup" / "auto"


def daily(db_path: Path, *, today: date | None = None) -> Backup:
    """每日備份，每週另留一份。同一天重跑會更新當天的檔案。"""
    today = today or day_of(datetime.now(UTC))
    saved = save(db_path, f"daily-{today:%Y%m%d}")
    year, week, _ = today.isocalendar()
    weekly = saved.path.with_name(f"weekly-{year}W{week:02}.sqlite")
    if not weekly.exists():
        partial = weekly.with_suffix(".tmp")
        shutil.copyfile(saved.path, partial)
        check(partial)
        os.replace(partial, weekly)
    _rotate(saved.path.parent)
    return saved


def before(db_path: Path, kind: str) -> Backup:
    """升級資料表或還原之前，留下目前的內容。"""
    saved = save(db_path, f"{kind}-{datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}")
    _rotate(saved.path.parent)
    return saved


def save(db_path: Path, name: str) -> Backup:
    """線上備份，不必停止網頁。確認內容完整後才換成正式檔名，失敗不會蓋掉舊的備份。"""
    target = folder(db_path) / f"{name}.sqlite"
    partial = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial.unlink(missing_ok=True)
        with closing(_open(db_path)) as source, closing(sqlite3.connect(partial)) as copy:
            source.backup(copy)
            # 備份只留一個檔案，方便搬移。
            copy.execute("PRAGMA journal_mode = DELETE")
        check(partial)
        os.replace(partial, target)
    except (OSError, sqlite3.Error) as exc:
        raise BackupError(f"備份失敗：{exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return _describe(target)


def check(path: Path) -> tuple[int, int]:
    """確認檔案可以開啟且內容完整，回傳資料表版本與論文數。"""
    try:
        with closing(_open(path)) as conn:
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise BackupError(f"{path.name} 內容損壞：{result[:200]}")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            papers = conn.execute("SELECT count(*) FROM papers").fetchone()[0]
    except sqlite3.Error as exc:
        raise BackupError(f"{path.name} 不是完整的資料庫：{exc}") from exc
    return version, papers


def available(db_path: Path) -> list[Backup]:
    """可還原的自動備份，由新到舊。損壞的不列出。"""
    found = []
    for path in _files(folder(db_path)):
        try:
            found.append(_describe(path))
        except BackupError:
            continue
    return sorted(found, key=lambda b: b.created_at, reverse=True)


def restore(db_path: Path, source: Path) -> Path | None:
    """用備份取代目前的資料庫，回傳還原前內容的位置。呼叫前要確認沒有流程正在執行。"""
    version, _ = check(source)
    if version > len(MIGRATIONS):
        raise BackupError("這份備份由較新的程式建立，請先更新程式")
    if not db_path.exists():
        shutil.copyfile(source, db_path)
        return None
    try:
        check(db_path)
    except BackupError:
        return _replace_damaged(db_path, source)
    saved = before(db_path, "before-restore").path
    try:
        with closing(_open(source)) as copy, closing(sqlite3.connect(db_path, timeout=30)) as live:
            copy.backup(live)
        check(db_path)
    except (OSError, sqlite3.Error) as exc:
        raise BackupError(f"還原失敗，請關閉網頁後再試：{exc}") from exc
    return saved


def _replace_damaged(db_path: Path, source: Path) -> Path:
    """目前的資料庫已損壞，無法線上覆寫。移到旁邊保留，不刪除。"""
    aside = db_path.parent / "backup" / f"damaged-{datetime.now():%Y%m%dT%H%M%S}.sqlite"
    try:
        aside.parent.mkdir(parents=True, exist_ok=True)
        os.replace(db_path, aside)
        for suffix in ("-wal", "-shm"):
            extra = db_path.with_name(db_path.name + suffix)
            if extra.exists():
                os.replace(extra, aside.with_name(aside.name + suffix))
        shutil.copyfile(source, db_path)
    except OSError as exc:
        raise BackupError(f"無法移開損壞的資料庫，請關閉網頁後再試：{exc}") from exc
    return aside


def _open(path: Path) -> sqlite3.Connection:
    """唯讀開啟。檔案不存在時報錯，不會建立空的資料庫。"""
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)


def _describe(path: Path) -> Backup:
    version, papers = check(path)
    return Backup(
        path=path,
        kind=_NAME.fullmatch(path.name).group(1),
        created_at=datetime.fromtimestamp(path.stat().st_mtime, UTC),
        papers=papers,
        schema_version=version,
    )


def _files(where: Path) -> list[Path]:
    return [p for p in where.glob("*.sqlite") if _NAME.fullmatch(p.name)] if where.exists() else []


def _rotate(where: Path) -> None:
    """每種各保留最新的幾份。檔名含日期，依檔名排序就是時間順序。"""
    for kind, keep in KEEP.items():
        same = sorted(p for p in _files(where) if _NAME.fullmatch(p.name).group(1) == kind)
        for old in same[:-keep]:
            old.unlink(missing_ok=True)
