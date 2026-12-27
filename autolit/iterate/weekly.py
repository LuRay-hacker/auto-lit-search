"""每週流程。每一步完成就存檔，中斷後從下一步續跑。"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from autolit.core import Database, Settings, open_db
from autolit.iterate import learning, proposals, versions

log = logging.getLogger("autolit.weekly")
_PROPOSAL_INTERVAL = timedelta(days=28)


class AlreadyRunning(RuntimeError):
    """另一個每週流程正在執行。"""


def run_weekly(settings: Settings) -> int:
    from autolit import llm, ranking, sources

    with _lock(settings), open_db(settings) as db:
        run_id, steps = _open(db, settings)

        def step(name: str, action: Callable[[], Any], *, required: bool = False) -> Any:
            """已完成的步驟直接沿用結果。非必要步驟失敗時記錄後繼續。"""
            if name in steps and "error" not in steps[name]:
                return steps[name]["result"]
            try:
                steps[name] = {"result": action()}
            except Exception as exc:
                steps[name] = {"error": str(exc)[:500] or type(exc).__name__}
                log.warning("%s 失敗：%s", name, exc)
                if required:
                    raise
            finally:
                db.execute(
                    "UPDATE runs SET stats = ? WHERE id = ?",
                    (json.dumps({"steps": steps}, ensure_ascii=False), run_id),
                )
            return steps[name].get("result")

        try:
            step("fetch", lambda: sources.fetch(db, settings).model_dump())
            step("versions", lambda: versions.advance(db, settings))
            recommended = step(
                "recommend",
                lambda: _recommend(db, settings, llm.get_llm(settings, "primary"), ranking),
                required=True,
            )
            step("enrich", lambda: sources.enrich(db, settings, _papers(db, recommended)))
            if _proposal_due(db):
                step(
                    "proposals",
                    lambda: proposals.propose_directions(
                        db, settings, llm.get_llm(settings, "primary")
                    ),
                )
        except BaseException as exc:
            db.execute(
                "UPDATE runs SET status = 'failed', error = ? WHERE id = ?",
                (str(exc)[:500] or type(exc).__name__, run_id),
            )
            raise
        db.execute(
            "UPDATE runs SET status = 'done', error = NULL, "
            "finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
            (run_id,),
        )
        return recommended


def due(db: Database, settings: Settings) -> bool:
    """距離上次完成是否已滿一週。排程每天檢查，關機錯過也會補跑。"""
    last = db.one("SELECT max(started_at) FROM runs WHERE kind = 'weekly' AND status = 'done'")[0]
    if not last:
        return True
    # 提早半天，避免每週的執行時間越拖越晚。
    wait = timedelta(days=settings.sources.since_days) - timedelta(hours=12)
    return datetime.now(UTC) - datetime.fromisoformat(last) >= wait


def _recommend(db: Database, settings: Settings, model: Any, ranking: Any) -> int:
    limit = settings.funnel.weekly
    try:
        return ranking.recommend(db, settings, model, depth="deep", limit=limit)
    except NotImplementedError:
        return ranking.recommend(db, settings, model, depth="abstract", limit=limit)


def _open(db: Database, settings: Settings) -> tuple[int, dict[str, Any]]:
    """續跑近期未完成的流程；太舊的重新開始，才會抓到新論文。"""
    with db.tx():
        last = db.one("SELECT * FROM runs WHERE kind = 'weekly' ORDER BY id DESC LIMIT 1")
        if last and last["status"] != "done":
            age = datetime.now(UTC) - datetime.fromisoformat(last["started_at"])
            if age < timedelta(days=settings.sources.since_days):
                db.execute(
                    "UPDATE runs SET status = 'running', error = NULL WHERE id = ?", (last["id"],)
                )
                return last["id"], json.loads(last["stats"]).get("steps", {})
            db.execute("UPDATE runs SET status = 'failed' WHERE id = ?", (last["id"],))
        return db.execute("INSERT INTO runs (kind) VALUES ('weekly')").lastrowid, {}


def _papers(db: Database, run_id: int) -> list[int]:
    rows = db.all("SELECT paper_id FROM recommendations WHERE run_id = ?", (run_id,))
    return [row["paper_id"] for row in rows]


def _proposal_due(db: Database) -> bool:
    last = db.one(
        "SELECT created_at, json_extract(body, '$.basis') AS basis FROM proposals "
        "ORDER BY id DESC LIMIT 1"
    )
    if not last:
        return True
    if last["basis"] != "feedback":
        # 上次還沒有標記可用。有了標記就不必等滿一個月。
        liked = sum(learning.load_labels(db).values())
        if liked >= proposals.MIN_SUPPORT:
            return True
    return datetime.now(UTC) - datetime.fromisoformat(last["created_at"]) >= _PROPOSAL_INTERVAL


@contextmanager
def _lock(settings: Settings) -> Iterator[None]:
    """同一時間只執行一個。使用系統檔案鎖，程式當掉時會自動釋放。"""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.data_dir / "weekly.lock", "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyRunning("每週流程正在執行中") from exc
        yield
