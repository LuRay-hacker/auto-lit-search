"""定期流程，分成每日與每週兩種模式。每一步完成就存檔，中斷後從下一步續跑。"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit

from autolit.core import Database, LLMError, QuotaExhausted, Settings, activity, backup, open_db
from autolit.core.day import day_of, day_start
from autolit.iterate import (
    audit,
    coverage,
    expert,
    follow_up,
    learning,
    proposals,
    spot_check,
    status,
    versions,
)

log = logging.getLogger("autolit.weekly")
_PROPOSAL_INTERVAL = timedelta(days=28)
_PROPOSAL_RETRY = timedelta(days=6, hours=12)
_FULL_FETCH = timedelta(days=6, hours=12)
# 失敗後隔多久才讓排程再試，避免一直重複連線。
_RETRY = timedelta(hours=1)
# 額度以外的失敗，一天最多自動執行幾次。額度用完時不會呼叫模型，不必限制。
_MAX_FAILURES = 3
# 剩餘額度低於這個比例時，不自動重查研究方向。
_RECHECK_QUOTA = 0.3
# 每隔多久評估一批舊論文。
_BACKLOG_EVERY = timedelta(minutes=55)
# 全速看舊論文時，每次排程檢查就連續做這麼久，下一次檢查再接著做。
_FAST_SECONDS = 600
# 每日流程以外，累積到幾篇才請專家判斷舊論文。
_LEAST_PICKS = 10
_READY_TRIES, _READY_SECONDS = 30, 10.0

Mode = Literal["daily", "weekly"]


class AlreadyRunning(RuntimeError):
    """另一個流程正在執行。"""


def run_weekly(settings: Settings, mode: Mode = "weekly") -> int:
    """執行一次流程，回傳推薦的 run_id。漏跑幾天時也只做一次的量，不會補跑多次。"""
    from autolit import llm

    with exclusive(settings), open_db(settings) as db:
        run_id, steps = _open(db, settings, mode)

        def step(name: str, action: Callable[[], Any], *, required: bool = False) -> Any:
            """已完成的步驟直接沿用結果。非必要步驟失敗時記錄後繼續。"""
            if name in steps and "error" not in steps[name]:
                return steps[name]["result"]
            _note_step(settings, run_id, name, "start")
            # 被強制關閉時沒有結果，不記結束，網頁會顯示中斷。
            ended = False
            try:
                steps[name] = {"result": action()}
                ended = True
            except Exception as exc:
                ended = True
                steps[name] = {
                    "error": str(exc)[:500] or type(exc).__name__,
                    "code": status.reason_code(exc),
                }
                log.warning("%s 失敗：%s", name, exc)
                if required:
                    raise
            finally:
                db.execute(
                    "UPDATE runs SET stats = json_set(stats, '$.steps', json(?)) WHERE id = ?",
                    (json.dumps(steps, ensure_ascii=False), run_id),
                )
                _note_status(db, settings, run_id)
                if ended:
                    _note_step(settings, run_id, name, "end", steps[name].get("code"))
            return steps[name].get("result")

        paused = settings.llm.primary in settings.llm.paused
        if settings.llm.primary == "codex" and not paused:
            _undo_update(db, settings)
        activity.prune(settings.data_dir / "activity")
        try:
            step("fetch", lambda: _fetch(db, settings, mode))
            if settings.llm.auditor:
                # 要在推薦之前，掠奪性期刊的新論文才不會被推薦。失敗時照常推薦，網頁會標示還沒審核。
                step("audit", lambda: audit.review(db, settings, new_only=True))
            step("versions", lambda: versions.advance(db, settings))
            recommended = step(
                "recommend",
                lambda: (
                    _finished(db, run_id, mode)
                    or _recommend(db, settings, llm.get_llm(settings, "primary"), mode)
                ),
                required=True,
            )
            step("enrich", lambda: _enrich(db, settings, recommended))
            if settings.llm.expert:
                step(
                    "expert",
                    lambda: expert.judge_new(
                        db, settings, expert.choose(db, settings), recommended
                    ),
                )
            if not paused and spot_check.due(db, settings):
                step(
                    "spot_check",
                    lambda: spot_check.check(db, settings, llm.get_llm(settings, "primary")),
                )
            if not paused and follow_up.tracked(db):
                step(
                    "follow_up",
                    lambda: follow_up.track(db, settings, llm.get_llm(settings, "primary")),
                )
            if (
                not paused
                and (target := follow_up.needs_recheck(db))
                and _recheck_allowed(db, settings)
            ):
                step("recheck", lambda: _recheck(db, settings, target))
            if not paused and _proposal_due(db):
                step(
                    "proposals",
                    lambda: proposals.propose_directions(
                        db, settings, llm.get_llm(settings, "primary")
                    ),
                )
            if mode == "daily" and settings.backlog.daily:
                step("backlog", lambda: _backlog(db, settings, least=1))
            # 放在最後，連線或計算太慢時都不影響今天的推薦與其他步驟。
            # 補進的論文排在其他新論文後面，有剩下的名額才評估。
            if span := coverage.due(db, settings):
                step("coverage", lambda: coverage.check(db, settings, *span))
        except BaseException as exc:
            db.execute(
                "UPDATE runs SET status = 'failed', error = ?, "
                "finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
                (str(exc)[:500] or type(exc).__name__, run_id),
            )
            news = _repair_tools(db, settings, steps) if isinstance(exc, Exception) else None
            if news:
                step("tools", lambda: news)
            if news and news["updated"]:
                # 已換上能用的新版，這次不算失敗，下一次排程檢查就重跑。
                db.execute(
                    "UPDATE runs SET stats = json_set(stats, '$.repaired', 1) WHERE id = ?",
                    (run_id,),
                )
            elif not isinstance(exc, QuotaExhausted):
                today = str(day_of(datetime.now(UTC)))
                db.execute(
                    "UPDATE runs SET stats = json_set(stats, '$.failures', json_object("
                    "'day', ?, 'count', ?)) WHERE id = ?",
                    (today, _failures(db, run_id, today) + 1, run_id),
                )
            _note_status(db, settings, run_id, final=True)
            raise
        db.execute(
            "UPDATE runs SET status = 'done', error = NULL, "
            "finished_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
            (run_id,),
        )
        # 完成後才備份，備份裡的紀錄才會是已完成。
        step("backup", lambda: backup.daily(settings.db_path).path.name)
        if settings.llm.primary == "codex" and not paused and (news := _update_tools(db, settings)):
            step("tools", lambda: news)
        _note_status(db, settings, run_id, final=True)
        return recommended


def continue_backlog(settings: Settings, *, now: datetime | None = None) -> int | None:
    """今天的推薦完成後，每隔一段時間再評估一批舊論文，直到今天的名額用完。

    分散在一天裡做，不會一次用掉 5 小時的額度。回傳這次評估幾篇，沒有要做的事時回傳 None。
    """
    if settings.backlog.fast:
        return _fast_backlog(settings)
    return _backlog_batch(settings, now or datetime.now(UTC))


def continue_audit(settings: Settings, *, now: datetime | None = None) -> int | None:
    """每次排程檢查時，接著審核還沒審的來源與論文。沒有要做的事時回傳 None。"""
    with open_db(settings) as db:
        if not audit.due(db, settings, now=now):
            return None
    with exclusive(settings), open_db(settings) as db:
        try:
            result = audit.review(db, settings)
            return result["judged"] + result.get("papers", 0)
        except LLMError as exc:
            # 額度用完或模型暫時不能用，之後的檢查會接著做。
            log.warning("來源審核沒有完成：%s", exc)
            return None


def _fast_backlog(settings: Settings) -> int | None:
    """連續做好幾批，直到時間到、額度暫時用完或沒有舊論文。每批都會存檔並放開執行鎖。"""
    started, total = time.monotonic(), None
    while time.monotonic() - started < _FAST_SECONDS:
        done = _backlog_batch(settings, datetime.now(UTC))
        if done is None:
            break
        total = (total or 0) + done
        if not done:
            break
    return total


def _backlog_batch(settings: Settings, now: datetime) -> int | None:
    with open_db(settings) as db:
        if _backlog_run(db, settings, now) is None or not ready(settings):
            return None
    with exclusive(settings), open_db(settings) as db:
        run_id = _backlog_run(db, settings, now)
        if run_id is None:
            return None
        _note_step(settings, run_id, "backlog", "start")
        try:
            entry: dict[str, Any] = {"result": _backlog(db, settings, least=_LEAST_PICKS)}
        except Exception as exc:
            entry = {
                "error": str(exc)[:500] or type(exc).__name__,
                "code": status.reason_code(exc),
            }
            log.warning("舊論文評估失敗：%s", exc)
        entry["at"] = f"{now:%Y-%m-%dT%H:%M:%SZ}"
        db.execute(
            "UPDATE runs SET stats = json_set(stats, '$.steps.backlog', json(?)) WHERE id = ?",
            (json.dumps(entry, ensure_ascii=False), run_id),
        )
        _note_status(db, settings, run_id, final=True)
        _note_step(settings, run_id, "backlog", "end", entry.get("code"))
        return entry.get("result", {}).get("evaluated", 0)


def _backlog_run(db: Database, settings: Settings, now: datetime) -> int | None:
    """現在該不該再評估一批。該做時回傳今天那次每日流程的編號。"""
    from autolit.ranking import backlog

    row = db.one("SELECT * FROM runs WHERE kind = 'daily' ORDER BY id DESC LIMIT 1")
    if not row or row["status"] != "done":
        return None
    if day_of(datetime.fromisoformat(row["started_at"])) != day_of(now):
        return None
    step = json.loads(row["stats"]).get("steps", {}).get("backlog") or {}
    last = datetime.fromisoformat(step.get("at") or row["finished_at"])
    if not settings.backlog.fast and now - last < _BACKLOG_EVERY:
        return None
    # 名額依每週額度算出，一天內不會變多。用完後今天就不必再查額度。全速時額度一恢復就要接著做，所以每次都查。
    limit = (step.get("result") or {}).get("limit", settings.backlog.daily)
    provider = settings.llm.readable
    if not settings.backlog.fast and backlog.evaluated_on(db, provider, day_of(now)) >= limit:
        return None
    return row["id"] if backlog.waiting(db, provider) or _can_judge(db, settings, now) else None


def _can_judge(db: Database, settings: Settings, now: datetime) -> bool:
    """舊論文的摘要都看完後，還有高分的等專家判斷，而且現在額度夠做至少一批。"""
    from autolit.ranking import budget

    if not settings.llm.expert or len(expert.picks_today(db, settings)) < _LEAST_PICKS:
        return False
    last = db.one(
        "SELECT ok, created_at FROM llm_calls WHERE purpose = 'expert' ORDER BY id DESC LIMIT 1"
    )
    if last and not last["ok"] and now - datetime.fromisoformat(last["created_at"]) < _RETRY:
        return False  # 剛失敗過，先等一陣子
    try:
        model = expert.choose(db, settings)
    except LLMError:
        return False
    return (
        budget.bulk_limit(db, model, _LEAST_PICKS, budget.EXPERT_COST, settings=settings)
        >= _LEAST_PICKS
    )


def _backlog(db: Database, settings: Settings, *, least: int) -> dict[str, Any]:
    """評估一批舊論文的摘要，再請 AI 專家判斷高分的。least 是累積到幾篇才問專家。"""
    from autolit.ranking import backlog

    result: dict[str, Any] = {"evaluated": 0, "code": None}
    if backlog.waiting(db, settings.llm.readable):
        try:
            taste = learning.taste(db, settings)
        except Exception:
            # 偏好只決定先看哪些，學不出來時依主題排序。
            log.exception("無法從判斷學出偏好")
            taste = None
        result = backlog.evaluate(db, settings, expert.choose_screener(db, settings), taste)
    if settings.llm.expert and backlog.to_judge(db, settings):
        try:
            result["expert"] = expert.judge_backlog(
                db, settings, expert.choose(db, settings), least=least
            )
        except LLMError as exc:
            # 專家暫時無法判斷時，下次再補，不影響摘要評估。
            log.warning("舊論文的專家判斷失敗：%s", exc)
            result["expert"] = {"error": str(exc)[:200], "code": exc.code}
    return result


def _update_tools(db: Database, settings: Settings) -> dict[str, Any] | None:
    """更新失敗時繼續用原本的版本，不影響流程。"""
    from autolit.llm.update import codex_update

    try:
        return codex_update(db, settings)
    except Exception as exc:
        log.warning("無法檢查 Codex CLI 的新版：%s", exc)
        return None


def _repair_tools(db: Database, settings: Settings, steps: dict[str, Any]) -> dict[str, Any] | None:
    """推薦因 Codex 失敗時，看看有沒有能用的新版。額度用完、沒登入或沒網路時不檢查。"""
    from autolit.llm.update import repair

    code = (steps.get("recommend") or {}).get("code")
    if "codex" in settings.llm.paused:
        return None
    if settings.llm.primary != "codex" or code not in ("model", "quota_unknown"):
        return None
    if not _reachable("registry.npmjs.org", 443):
        return None
    try:
        return repair(db, settings)
    except Exception as exc:
        log.warning("無法尋找能用的 Codex CLI：%s", exc)
        return None


def _undo_update(db: Database, settings: Settings) -> None:
    from autolit.llm.update import undo_if_broken

    try:
        if undone := undo_if_broken(db, settings):
            log.warning("Codex CLI %s 不能用，已換回 %s", undone["undone"], undone["version"])
    except Exception:
        log.exception("無法檢查 Codex CLI 的更新")


def _note_step(
    settings: Settings, run_id: int, name: str, state: str, code: str | None = None
) -> None:
    activity.record(
        settings.data_dir / "activity", "step", run_id=run_id, name=name, state=state, code=code
    )


def _note_status(db: Database, settings: Settings, run_id: int, *, final: bool = False) -> None:
    """狀態只供顯示，整理失敗不影響流程。"""
    try:
        status.update(db, settings, run_id, final=final)
    except Exception:
        log.exception("無法整理執行狀態")


def due(
    db: Database, settings: Settings, mode: Mode = "weekly", *, now: datetime | None = None
) -> bool:
    """這次該不該執行。排程在登入後和每隔幾分鐘各問一次，到期就盡快執行。"""
    now = (now or datetime.now(UTC)).astimezone()
    latest = db.one(
        "SELECT id, status, finished_at, json_extract(stats, '$.repaired') AS repaired "
        "FROM runs WHERE kind = ? ORDER BY id DESC LIMIT 1",
        (mode,),
    )
    waits = latest and latest["status"] == "failed" and not latest["repaired"]
    if waits and latest["finished_at"]:
        if now - datetime.fromisoformat(latest["finished_at"]) < _RETRY:
            return False
        if _failures(db, latest["id"], str(day_of(now))) >= _MAX_FAILURES:
            return False
    kinds = "('daily', 'weekly')" if mode == "daily" else "('weekly')"
    last = db.one(f"SELECT max(started_at) FROM runs WHERE kind IN {kinds} AND status = 'done'")[0]
    if not last:
        return True
    # 以日期計算，每週固定在同一天，不會隨執行時刻越來越早或越來越晚。
    passed = day_of(now) - day_of(datetime.fromisoformat(last))
    return passed.days >= (1 if mode == "daily" else settings.sources.since_days)


def _failures(db: Database, run_id: int, day: str) -> int:
    """這次流程在某一天已失敗幾次，不含額度用完。"""
    stats = json.loads(db.one("SELECT stats FROM runs WHERE id = ?", (run_id,))[0])
    failures = stats.get("failures") or {}
    return failures["count"] if failures.get("day") == day else 0


def ready(settings: Settings, *, sleep: Callable[[float], None] = time.sleep) -> bool:
    """剛開機或喚醒時，等網路與 Ollama 就緒，最多等五分鐘。

    沒有網路就等下次檢查。只有 Ollama 沒開時照常執行，讓錯誤顯示在網頁上，使用者才知道要處理。
    """
    ollama = urlsplit(settings.embedding.base_url)
    for _ in range(_READY_TRIES):
        online = _reachable("github.com", 443)
        if online and _reachable(ollama.hostname or "127.0.0.1", ollama.port or 80):
            return True
        sleep(_READY_SECONDS)
    return online


def _reachable(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=5).close()
    except OSError:
        return False
    return True


def _fetch(db: Database, settings: Settings, mode: Mode) -> dict[str, Any]:
    """先取回雲端每天抓好的 arXiv 與 OpenAlex，雲端有缺漏的來源才由電腦直接抓。

    其他會議與期刊更新慢，每日模式一週抓一次就夠。
    """
    from autolit import sources
    from autolit.sources import cloud

    full = mode == "weekly" or not _recent_step(db, "fetch", _FULL_FETCH, "result.full")
    online = cloud.fetch_cloud(db, settings)
    wanted = [
        name
        for name in sources.SOURCES
        if (name in online.errors if name in cloud.SOURCES else full)
    ]
    result: dict[str, Any] = {"cloud": online.model_dump()}
    if wanted:
        # 不指定日期，才會從上次成功的日期接續，補齊雲端缺漏的部分。
        report = sources.fetch(db, settings, sources=wanted)
        result["direct"] = report.model_dump()
        full = full and not status.incomplete(settings, report.errors)
    # 有來源失敗時不算完整，明天會再抓一次。
    return {**result, "full": full}


def _enrich(db: Database, settings: Settings, run_id: int) -> dict[str, Any]:
    """更新推薦論文的資料。撤回核對另外連 arXiv，連不上時不影響其他資料。"""
    from autolit import sources

    error = None
    try:
        sources.recheck_withdrawn(db, settings)
    except sources.SourceError as exc:
        error = str(exc)[:500]
    return {
        "updated": sources.enrich(db, settings, _papers(db, run_id)),
        "withdrawn_error": error,
    }


def _recheck_allowed(db: Database, settings: Settings) -> bool:
    """自動重查每週最多一次，而且要有足夠的額度。查不到額度時不做。"""
    from autolit import llm

    if _recent_step(db, "recheck", timedelta(days=7), "result.proposal"):
        return False
    # 失敗後隔幾天再試，避免每天消耗額度。
    if _recent_step(db, "recheck", timedelta(days=3), "error"):
        return False
    try:
        model = llm.get_llm(settings, "primary")
        windows = model.quota() if hasattr(model, "quota") else []
    except LLMError:
        return False
    return all(window.remaining >= _RECHECK_QUOTA for window in windows)


def _recheck(db: Database, settings: Settings, proposal_id: int) -> dict[str, Any]:
    from autolit import llm

    result = proposals.recheck(db, settings, llm.get_llm(settings, "primary"), proposal_id)
    return {"proposal": proposal_id, "result": result["result"]}


def _recent_step(db: Database, name: str, within: timedelta, field: str) -> bool:
    """近期的流程中，某個步驟是否有指定的非空結果。"""
    since = f"{datetime.now(UTC) - within:%Y-%m-%dT%H:%M:%SZ}"
    return bool(
        db.one(
            "SELECT 1 FROM runs WHERE kind IN ('daily', 'weekly') AND started_at >= ? "
            "AND coalesce(json_extract(stats, ?), 0) <> 0",
            (since, f"$.steps.{name}.{field}"),
        )
    )


def _recommend(db: Database, settings: Settings, model: Any, mode: Mode) -> int:
    from autolit import ranking

    daily = mode == "daily"
    limit = settings.daily.recommend if daily else settings.funnel.weekly
    extra = {}
    if len(settings.llm.screeners) > 1:
        screener = expert.choose_screener(db, settings)
        extra = {"screener": screener} if screener.name != model.name else {}
    return ranking.recommend(db, settings, model, depth="deep", limit=limit, daily=daily, **extra)


def _finished(db: Database, run_id: int, mode: Mode) -> int | None:
    """推薦已存檔、還沒記錄步驟就中斷時，沿用那份清單，不再產生第二份。"""
    return db.one(
        "SELECT max(id) FROM runs WHERE kind = 'recommend' AND depth = 'deep' "
        "AND status = 'done' AND id > ? AND coalesce(json_extract(stats, '$.mode'), 'weekly') = ?",
        (run_id, mode),
    )[0]


def _open(db: Database, settings: Settings, mode: Mode) -> tuple[int, dict[str, Any]]:
    """續跑近期未完成的流程；太舊的重新開始，才會抓到新論文。"""
    with db.tx():
        last = db.one("SELECT * FROM runs WHERE kind = ? ORDER BY id DESC LIMIT 1", (mode,))
        if last and last["status"] != "done":
            oldest = (
                day_start()
                if mode == "daily"
                else datetime.now(UTC) - timedelta(days=settings.sources.since_days)
            )
            if datetime.fromisoformat(last["started_at"]) >= oldest:
                db.execute(
                    "UPDATE runs SET status = 'running', error = NULL, finished_at = NULL, "
                    "stats = json_remove(stats, '$.repaired') WHERE id = ?",
                    (last["id"],),
                )
                return last["id"], json.loads(last["stats"]).get("steps", {})
            db.execute("UPDATE runs SET status = 'failed' WHERE id = ?", (last["id"],))
        return db.execute("INSERT INTO runs (kind) VALUES (?)", (mode,)).lastrowid, {}


def _papers(db: Database, run_id: int) -> list[int]:
    rows = db.all("SELECT paper_id FROM recommendations WHERE run_id = ?", (run_id,))
    return [row["paper_id"] for row in rows]


def _proposal_due(db: Database) -> bool:
    # 失敗後等一週再試，避免每日模式天天消耗額度。
    if _recent_step(db, "proposals", _PROPOSAL_RETRY, "error"):
        return False
    last = db.one(
        "SELECT created_at, json_extract(body, '$.basis') AS basis FROM proposals "
        "ORDER BY id DESC LIMIT 1"
    )
    if not last:
        return True
    # 有了更能代表使用者的標記，就不必等滿一個月。
    order = proposals.BASES.index
    if order(proposals.available_basis(db)) < order(last["basis"]):
        return True
    return datetime.now(UTC) - datetime.fromisoformat(last["created_at"]) >= _PROPOSAL_INTERVAL


@contextmanager
def exclusive(settings: Settings) -> Iterator[None]:
    """會使用模型的流程同一時間只執行一個。使用系統檔案鎖，程式當掉時會自動釋放。"""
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
            raise AlreadyRunning("另一個流程正在執行中") from exc
        yield
