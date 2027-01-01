"""網頁路由。只供本機使用。"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from autolit import sources
from autolit.core import (
    Database,
    Paper,
    Settings,
    get_paper,
    get_papers,
    open_db,
    quote_in_text,
    withdrawn_papers,
)
from autolit.core.day import day_of
from autolit.iterate import expert
from autolit.sources import manual
from autolit.web import activity, feedback, iteration, library, status, zotero
from autolit.web.ris import to_ris
from autolit.web.tex import plain_title

HERE = Path(__file__).parent
# 首頁合併顯示幾天的每日推薦，包含今天。
DAILY_WINDOW = 7
# 每天最先看的幾篇。
TOP = 3
LOOPBACK = ("127.0.0.1", "localhost")
CSP = (
    "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


def _local(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone()
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone()


def _clock(value: str | datetime) -> str:
    return f"{_local(value):%H:%M}"


def _clock_after(value: str | datetime, start: str | datetime) -> str:
    """和開始不同天時加上日期，跨過午夜才不會誤會。"""
    moment = _local(value)
    same = moment.date() == _local(start).date()
    return _clock(value) if same else f"{moment.month} 月 {moment.day} 日 {_clock(value)}"


def _duration(seconds: float) -> str:
    if seconds < 1:
        return "不到 1 秒"
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        rest = 0
    parts = [(hours, "小時"), (minutes, "分"), (rest, "秒")]
    # 不換行空格，窄畫面才不會從時間中間斷開。
    return "\u00a0".join(f"{n}\u00a0{unit}" for n, unit in parts if n)


def _local_time(value: str | datetime | None) -> str:
    if not value:
        return ""
    moment = _local(value)
    return f"{moment.year} 年 {moment.month} 月 {moment.day} 日 {moment:%H:%M}"


def _task_time(value: str) -> str:
    """Windows 排程回傳的本機時間，例如 12/28/2026 10:00:00。看不懂的格式就照原樣顯示。"""
    try:
        moment = datetime.strptime(value, "%m/%d/%Y %H:%M:%S")
    except ValueError:
        return value
    return _local_time(moment.isoformat())


def _evidence(raw: str, paper: Paper) -> list[dict[str, Any]]:
    """摘要引句當場再核對一次；全文不在資料庫，只標示來源。"""
    items = []
    for item in json.loads(raw):
        from_abstract = item["source"] == "abstract"
        ok = not from_abstract or quote_in_text(item["quote"], paper.abstract or "")
        items.append(
            {"quote": item["quote"], "source": "摘要" if from_abstract else "全文", "ok": ok}
        )
    return items


def _reading(db: Database, run: Any, rec: Any) -> dict[str, Any] | None:
    """這篇推薦所依據的深讀筆記。只看摘要的論文回傳 None。"""
    sources = {item["source"] for item in json.loads(rec["evidence"])}
    if run["depth"] != "deep" or sources == {"abstract"}:
        return None
    row = db.one(
        "SELECT result FROM evaluations WHERE paper_id = ? AND stage = 'deep' "
        "AND created_at <= ? ORDER BY id DESC LIMIT 1",
        (rec["paper_id"], rec["created_at"]),
    )
    if row is None:
        return None
    return _notes(db, json.loads(row["result"]))


def _late_reading(db: Database, rec: Any) -> dict[str, Any] | None:
    """推薦時只看摘要、之後才補讀全文的分析。"""
    row = db.one(
        "SELECT result FROM evaluations WHERE paper_id = ? AND stage = 'deep' "
        "AND created_at >= ? ORDER BY id DESC LIMIT 1",
        (rec["paper_id"], rec["created_at"]),
    )
    return json.loads(row["result"]) if row else None


def _pdf_state(paper: Paper, imported: set[int]) -> str | None:
    """還沒讀全文的論文：已收到使用者的 PDF，或需要使用者提供。"""
    if paper.id in imported:
        return "received"
    return "needed" if sources.needs_manual_pdf(paper) else None


def _missing(db: Database, imported: set[int]) -> list[Paper]:
    """推薦過、沒讀過全文、也沒有可自動下載版本的論文，新的在前。"""
    rows = db.all(
        "SELECT paper_id, max(id) AS latest FROM recommendations WHERE paper_id NOT IN "
        "(SELECT paper_id FROM evaluations WHERE stage = 'deep') GROUP BY paper_id "
        "ORDER BY latest DESC"
    )
    papers = [get_paper(db, row["paper_id"]) for row in rows]
    return [p for p in papers if p and _pdf_state(p, imported) == "needed"]


def _notes(db: Database, notes: dict[str, Any]) -> dict[str, Any]:
    closest = [
        {"paper": paper, "difference": item["difference_zh"]}
        for item in notes.get("closest", [])
        if (paper := get_paper(db, item["paper_id"]))
    ]
    return {
        "closest": closest,
        "limitation": notes.get("limitation_zh"),
        "next_step": notes.get("next_step_zh"),
    }


def _ranked_label(params: str | None) -> str:
    """說明排序依據。只從 AI 專家的判斷學到的結果，不能說成使用者的偏好。"""
    preference = json.loads(params or "{}").get("preference")
    if not preference:
        return "依評分推薦"
    raters = preference.get("raters") or {}
    if "expert" not in raters:
        return "符合偏好"
    return "符合你和 AI 專家的判斷" if "user" in raters else "符合 AI 專家判斷"


def _finished_runs(db: Database) -> list[dict[str, Any]]:
    """完成的推薦，由新到舊。每日清單可以是 0 篇，每週清單沒有論文就不列。"""
    runs = []
    for row in db.all(
        "SELECT runs.*, v.params, "
        "(SELECT count(*) FROM recommendations r WHERE r.run_id = runs.id) AS count "
        "FROM runs LEFT JOIN ranker_versions v ON v.id = runs.ranker_version_id "
        "WHERE kind = 'recommend' AND runs.status = 'done' ORDER BY runs.id DESC"
    ):
        stats = json.loads(row["stats"])
        daily = stats.get("mode") == "daily"
        if not daily and not row["count"]:
            continue
        finished = row["finished_at"] or row["started_at"]
        runs.append(
            {
                **dict(row),
                "daily": daily,
                # 較早的紀錄沒有這兩個數字，保留 None，不當成 0。
                "new_arxiv": stats.get("new_arxiv"),
                "new_waiting": stats.get("new_waiting"),
                "date": day_of(_local(finished)),
                # 以整份清單使用的版本判斷，不逐篇查版本，避免透露是哪一版選的。
                "label": _ranked_label(row["params"]),
            }
        )
    return runs


def _cards(db: Database, run: dict[str, Any], imported: set[int]) -> list[dict[str, Any]]:
    cards, withdrawn = [], withdrawn_papers(db)
    rows = db.all("SELECT * FROM recommendations WHERE run_id = ? ORDER BY position", (run["id"],))
    old = library.old_papers(db, [row["paper_id"] for row in rows])
    rescued = expert.rescued(db)
    for row in rows:
        paper = get_paper(db, row["paper_id"])
        reading = _reading(db, run, row)
        late = None if reading else _late_reading(db, row)
        lines = (late or row)["reason_zh"].split("\n")
        cards.append(
            {
                "paper": paper,
                "withdrawn": paper.id in withdrawn,
                "audit": library.audited(db, paper.id),
                "added": library.found_by_check(db, paper.id),
                "old": paper.id in old,
                "rescued": paper.id in rescued,
                "run": run,
                "rec": row,
                # 新資料是三行：白話說明、論文做了什麼、系統推測。舊資料只有一行。
                "reason": lines if len(lines) == 3 else None,
                "brief": lines[0] if len(lines) == 3 else lines[0].split("。")[0] + "。",
                "evidence": _evidence(
                    json.dumps(late["evidence"]) if late else row["evidence"], paper
                ),
                "late": late is not None,
                "pdf": _pdf_state(paper, imported) if not reading and not late else None,
                "state": feedback.state(db, paper.id),
                "expert": feedback.state(db, paper.id, "expert"),
                "reading": _notes(db, late) if late else reading,
            }
        )
    return cards


def _expert_summary(cards: list[dict[str, Any]]) -> str:
    """還沒判斷的要另外說明，避免看起來像是 AI 專家認為不值得讀。"""
    # 補選的一定是值得讀，算進去會高估推薦的準確度，所以另外列出。
    marks = [card["expert"]["worth_reading"] for card in cards if not card["rescued"]]
    waiting = marks.count(None)
    text = f"AI 專家認為值得讀 {marks.count(1)} 篇"
    if waiting:
        text += f"，{waiting} 篇尚未判斷"
    extra = len(cards) - len(marks)
    return f"{text}，另外補選 {extra} 篇" if extra else text


def _groups(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """先讀的幾篇、其餘、AI 專家認為不值得讀的。只改顯示順序，不改推薦紀錄。"""

    def verdict(card: dict[str, Any]) -> int | None:
        own = card["state"]["worth_reading"]
        return card["expert"]["worth_reading"] if own is None else own

    rejected = [
        c
        for c in cards
        if c["expert"]["worth_reading"] == 0 and c["state"]["worth_reading"] is None
    ]
    rest = [c for c in cards if c not in rejected]
    # 已讀的不必再推到最前面。還沒判斷的排在認為值得讀的後面。
    ready = [c for c in rest if verdict(c) != 0 and c["state"]["reading_state"] != "read"]
    top = sorted(ready, key=lambda c: verdict(c) is None)[:TOP]
    # 篇數很少時不必再分。
    if len(cards) <= TOP:
        top, rest = [], [c for c in cards if c not in rejected]
    rest = [c for c in rest if c not in top]
    number = 0
    groups = []
    for kind, group in (("top", top), ("rest", rest), ("rejected", rejected)):
        for card in group:
            number += 1
            card["number"] = number
        if group:
            groups.append({"kind": kind, "cards": group})
    return groups


def _section(
    db: Database,
    day: date,
    runs: list[dict[str, Any]],
    imported: set[int],
    arxiv: set[str],
    split: bool,
) -> dict[str, Any]:
    """同一天的推薦。一天可能執行不只一次。"""
    cards = [card for run in runs for card in _cards(db, run, imported)]
    # 較早的每日清單混有舊論文。推薦紀錄不變，只是改到舊論文庫顯示。
    old = [card for card in cards if card["old"]] if split else []
    cards = [card for card in cards if card not in old]
    full = library.full(db, [run["id"] for run in runs])
    return {
        "date": day,
        "moved": len(old),
        "full": len(full),
        "runs": ",".join(str(run["id"]) for run in runs),
        "ran": bool(runs),
        "cards": cards,
        "expert": _expert_summary(cards),
        "groups": _groups(cards),
        # 每次都確定抓取成功，才能說這一天沒有新論文。沒有紀錄的不算成功。
        "no_new": bool(cards) and all(run["new_arxiv"] == 0 for run in runs) and arxiv == {"ok"},
        # 當天只要有一次成功，就會從上次成功的日期補齊。
        "fetch_failed": "failed" in arxiv and "ok" not in arxiv,
    }


def get_db(request: Request) -> Iterator[Database]:
    with open_db(request.app.state.settings) as db:
        yield db


Db = Annotated[Database, Depends(get_db)]


def create_app(settings: Settings) -> FastAPI:
    """建立網頁應用程式。每個請求各開一個資料庫連線。"""
    if settings.web.host not in LOOPBACK:
        raise ValueError("網頁只能在本機開放，web.host 必須是 127.0.0.1 或 localhost")

    app = FastAPI(title="論文推薦", docs_url=None, redoc_url=None, openapi_url=None)
    # 檢查 Host，避免外部網站利用 DNS 重新綁定讀取本機資料。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOOPBACK))
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["local_time"] = _local_time
    templates.env.filters["plain_title"] = plain_title
    templates.env.filters["clock"] = _clock
    templates.env.filters["clock_after"] = _clock_after
    templates.env.filters["duration"] = _duration
    # 內建的 groupby 會重新排序，這裡保留原本的順序。
    templates.env.filters["groupby_order"] = lambda items, key: [
        (value, list(group)) for value, group in groupby(items, key=itemgetter(key))
    ]
    # 啟動時就載入全部畫面檔。否則更新程式後，執行中的舊程式會讀到新畫面而出錯。
    templates.env.auto_reload = False
    for name in templates.env.list_templates():
        templates.env.get_template(name)
    templates.env.globals["asset_version"] = int(
        max(path.stat().st_mtime for path in (HERE / "static").rglob("*"))
    )

    def reading_counts() -> dict[str, int]:
        with open_db(settings) as db:
            return library.reading_counts(db)

    templates.env.globals["reading_counts"] = reading_counts
    app.state.settings = settings
    app.state.evaluation = (None, None)
    match = activity.TopicMatch()
    app.state.zotero_url = zotero.BASE_URL

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            # 其他網站不能替使用者送出標記。
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "只接受本機網頁送出的要求"}, status_code=403)
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "格式必須是 JSON"}, status_code=415)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def page(request: Request, name: str, status_code: int = 200, **context: Any) -> HTMLResponse:
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request, db: Db):
        return show_run(request, db, None)

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(request: Request, db: Db, run_id: int):
        return show_run(request, db, run_id)

    def show_run(request: Request, db: Database, run_id: int | None):
        runs = _finished_runs(db)
        if run_id is None:
            # 首頁以每日清單為主，手動產生的每週清單另外列出。
            run = next((r for r in runs if r["daily"]), runs[0] if runs else None)
        else:
            run = next((r for r in runs if r["id"] == run_id), None)
        if run_id is not None and run is None:
            raise HTTPException(404, "找不到這份推薦清單")
        today = day_of(datetime.now().astimezone())
        # 每日清單在首頁合併近 7 天，只展開最新有論文的一天；指定某一期時只顯示那一期。
        merged = run_id is None and run is not None and run["daily"]
        if merged:
            shown = [r for r in runs if r["daily"] and (today - r["date"]).days < DAILY_WINDOW]
            # 今天還沒有結果時也要說明，避免把昨天的推薦當成今天的。
            days = sorted({today, *(r["date"] for r in shown)}, reverse=True)
        else:
            shown = [run] if run else []
            days = [r["date"] for r in shown]
        imported = sources.imported(db, settings)
        arxiv = status.arxiv_states(db)
        sections = [
            _section(
                db,
                day,
                [r for r in shown if r["date"] == day],
                imported,
                arxiv.get(day, set()),
                merged,
            )
            for day in days
        ]
        cards = [card for section in sections for card in section["cards"]]
        return page(
            request,
            "recommendations.html",
            nav="home",
            run=run,
            merged=merged,
            open_date=next((s["date"] for s in sections if s["cards"]), None),
            today=today,
            sections=sections,
            cards=cards,
            split=bool(cards),
            others=[r for r in runs if r["count"] and r not in shown],
            full=sum(c["reading"] is not None for c in cards),
            expert=_expert_summary(cards),
            rescued=sum(card["rescued"] for card in cards),
            moved=sum(section["moved"] for section in sections),
            health=status.overview(db) if run_id is None else None,
            directions=iteration.highlights(
                db, f"{datetime.now(UTC) - timedelta(days=DAILY_WINDOW):%Y-%m-%dT%H:%M:%SZ}"
            )
            if run_id is None
            else None,
        )

    @app.get("/status/next", response_class=HTMLResponse)
    def next_check(request: Request):
        # 查詢 Windows 排程要一兩秒，所以展開系統狀態時才另外載入。
        from autolit.iterate import schedule

        try:
            task, error = schedule.status(), None
            if task:
                task = {**task, "next": _task_time(task["next"])}
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            task, error = None, str(exc)
        return page(request, "_next.html", task=task, error=error)

    @app.get("/library", response_class=HTMLResponse)
    def papers(request: Request, db: Db):
        try:
            filters = library.Filters.model_validate(dict(request.query_params))
        except ValidationError as exc:
            raise HTTPException(404, "篩選條件不正確") from exc
        in_old = filters.list in ("picks", "pending", "old", "classic")
        health = status.overview(db) if in_old else {}
        chosen = {k: v for k, v in filters.model_dump().items() if v and k != "page"}
        if filters.range:
            # 快速選項優先於先前填的日期。
            chosen = {k: v for k, v in chosen.items() if k not in ("since", "until")}
        if filters.range == "all":
            del chosen["range"]
        shown = filters.resolved(day_of(datetime.now().astimezone()))
        found = library.search(db, shown, settings)
        return page(
            request,
            "library.html",
            nav="home"
            if filters.list in ("new", "full")
            else "library"
            if in_old
            else filters.list or "all",
            split=bool(found["items"]),
            f=shown,
            auto_sort=not filters.sort,
            ranges=library.RANGES,
            sorts={
                key: label
                for key, label in library.SORTS.items()
                if key != "rank" or filters.list not in ("picks", "pending")
            },
            tier_names=library.TIERS,
            pick_score=settings.backlog.min_quality,
            options=library.options(db),
            result=found,
            progress=library.progress(db, health["backlog"])
            if in_old and filters.list != "classic"
            else None,
            filtered=bool(chosen.keys() - {"list", "sort", "runs"}),
            link=lambda **change: (
                "/library?" + urlencode({k: v for k, v in {**chosen, **change}.items() if v})
            ),
        )

    @app.get("/calibration", response_class=HTMLResponse)
    def calibration(request: Request, db: Db, n: int | None = None, rater: feedback.Rater = "user"):
        items = db.all("SELECT paper_id FROM calibration_items ORDER BY position")
        marks = [feedback.state(db, row["paper_id"], rater)["worth_reading"] for row in items]
        if n is None:
            n = next((i for i, mark in enumerate(marks, 1) if mark is None), None)
        elif not 1 <= n <= len(items):
            raise HTTPException(404, "沒有這一篇")
        # 只傳論文本身。標記前不能看到系統分數、分組與推薦理由。
        paper = get_paper(db, items[n - 1]["paper_id"]) if n else None
        return page(
            request,
            "calibration.html",
            nav="calibration",
            marks=marks,
            done=sum(mark is not None for mark in marks),
            n=n,
            paper=paper,
            state=feedback.state(db, paper.id, rater) if paper else None,
            rater=rater,
            url="/calibration?rater=expert" if rater == "expert" else "/calibration?rater=user",
            # 專家作業時不需要看到這些；使用者則要知道 AI 專家已判斷，不必再標。
            expert=feedback.state(db, paper.id, "expert") if paper and rater == "user" else None,
            expert_done=sum(
                feedback.state(db, row["paper_id"], "expert")["worth_reading"] is not None
                for row in items
            )
            if rater == "user"
            else 0,
        )

    @app.post("/api/calibration")
    def create_calibration(db: Db):
        from autolit import ranking
        from autolit.ranking.errors import RankingError

        try:
            return {"count": len(ranking.calibration_sample(db, settings))}
        except RankingError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/proposals", response_class=HTMLResponse)
    def proposals(request: Request, db: Db):
        items = iteration.proposals(db)
        return page(
            request, "proposals.html", nav="proposals", items=items, split=bool(items), unit="個"
        )

    @app.post("/api/proposals/{proposal_id}")
    def decide(db: Db, proposal_id: int, change: iteration.DecisionIn):
        result = iteration.decide(db, proposal_id, change)
        if result is None:
            raise HTTPException(404, "找不到這個提案")
        return result

    @app.get("/quality", response_class=HTMLResponse)
    def quality(request: Request, db: Db):
        return page(
            request,
            "quality.html",
            nav="quality",
            versions=iteration.versions(db),
            verdicts=iteration.verdicts(db),
        )

    @app.get("/quality/evaluation", response_class=HTMLResponse)
    def evaluation(request: Request, db: Db):
        # 回測要算幾秒，所以由網頁另外載入，資料沒變時沿用上次的結果。
        from autolit import iterate
        from autolit.ranking.errors import RankingError

        try:
            inputs = iteration.evaluation_inputs(db, settings)
            known, report = app.state.evaluation
            if inputs != known:
                report = iterate.evaluate(db, settings)
                app.state.evaluation = (inputs, report)
        except RankingError as exc:
            return page(request, "_evaluation.html", error=str(exc))
        rows = [
            (iteration.METHODS.get(name, name), result)
            for name, result in sorted(
                report["methods"].items(), key=lambda item: item[0] != "current"
            )
        ]
        return page(request, "_evaluation.html", report=report, rows=rows)

    @app.post("/api/ranker-versions/{version_id}/activate")
    def activate(db: Db, version_id: int):
        from autolit import iterate

        try:
            iterate.activate(db, version_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"active": version_id}

    @app.get("/pdfs", response_class=HTMLResponse)
    def pdfs(request: Request, db: Db):
        folder = manual.folder(settings)
        folder.mkdir(parents=True, exist_ok=True)
        files = manual.scan(db, settings)
        matched = {pdf.paper_id for pdf in files if pdf.paper_id is not None}
        read = {
            row["paper_id"]
            for row in db.all("SELECT DISTINCT paper_id FROM evaluations WHERE stage = 'deep'")
        }
        recommended = {r["paper_id"] for r in db.all("SELECT paper_id FROM recommendations")}
        return page(
            request,
            "pdfs.html",
            nav="pdfs",
            folder=folder,
            failed=[pdf for pdf in files if pdf.paper_id is None],
            matched=[
                {
                    "name": f.name,
                    "paper": get_paper(db, f.paper_id),
                    "state": "已讀全文"
                    if f.paper_id in read
                    else "等待讀全文"
                    if f.paper_id in recommended
                    else "還沒推薦過，評估到這篇時會用",
                }
                for f in files
                if f.paper_id is not None
            ],
            missing=_missing(db, matched),
        )

    @app.get("/history", response_class=HTMLResponse)
    def history(request: Request, db: Db):
        rows = db.all("SELECT * FROM latest_feedback ORDER BY id DESC")
        entries = [{"paper": get_paper(db, r["paper_id"]), "state": dict(r)} for r in rows]
        return page(
            request,
            "history.html",
            nav="history",
            groups=[
                (name, rater, worth, group)
                for name, rater, worth in (
                    ("你認為值得讀", "user", 1),
                    ("你認為不值得讀", "user", 0),
                    ("只有補充意見", "user", None),
                    ("AI 專家認為值得讀", "expert", 1),
                    ("AI 專家認為不值得讀", "expert", 0),
                )
                if (
                    group := [
                        e
                        for e in entries
                        if (e["state"]["rater"], e["state"]["worth_reading"]) == (rater, worth)
                    ]
                )
            ],
            total=len(entries),
        )

    @app.get("/activity", response_class=HTMLResponse)
    def activity_page(request: Request, db: Db):
        return page(
            request,
            "activity.html",
            nav="activity",
            now=activity.now(db, settings),
            runs=activity.run_list(db, settings),
            instructions=activity.instructions(settings),
            local={
                "model": settings.embedding.model,
                "input": activity.local_input(settings),
                "terms": settings.topics.core_terms + settings.topics.adjacent_terms,
            },
            keep_days=activity.KEEP_DAYS,
        )

    @app.get("/activity/now", response_class=HTMLResponse)
    def activity_now(request: Request, db: Db):
        return page(request, "_activity_now.html", now=activity.now(db, settings))

    @app.get("/activity/runs/{run_id}", response_class=HTMLResponse)
    def activity_run(request: Request, db: Db, run_id: int):
        run = activity.run_detail(db, settings, run_id)
        if run is None:
            raise HTTPException(404, "找不到這次執行")
        return page(request, "activity_run.html", nav="activity", run=run)

    @app.get("/activity/calls/{call_id}", response_class=HTMLResponse)
    def activity_call(request: Request, db: Db, call_id: str):
        call = activity.call_detail(db, settings, call_id)
        if call is None:
            raise HTTPException(404, "找不到這筆紀錄")
        return page(
            request,
            "activity_call.html",
            nav="activity",
            call=call,
            keep_days=activity.KEEP_DAYS,
        )

    @app.get("/activity/papers/{paper_id}", response_class=HTMLResponse)
    def activity_paper(request: Request, db: Db, paper_id: int):
        found = activity.journey(db, settings, paper_id, match)
        if found is None:
            raise HTTPException(404, "找不到這篇論文")
        return page(
            request,
            "activity_paper.html",
            nav="activity",
            j=found,
            model=settings.embedding.model,
            local_input=activity.local_input(settings),
        )

    @app.post("/api/papers/{paper_id}/feedback")
    def mark(db: Db, paper_id: int, change: feedback.FeedbackIn):
        required_paper(db, paper_id)
        if change.run_id is not None and not db.one(
            "SELECT 1 FROM recommendations WHERE run_id = ? AND paper_id = ?",
            (change.run_id, paper_id),
        ):
            raise HTTPException(404, "這篇論文不在這份推薦清單中")
        return feedback.save(db, paper_id, change)

    def required_paper(db: Database, paper_id: int) -> Paper:
        paper = get_paper(db, paper_id)
        if paper is None:
            raise HTTPException(404, "找不到這篇論文")
        return paper

    @app.get("/api/papers/{paper_id}/zotero")
    def zotero_state(db: Db, paper_id: int):
        paper = required_paper(db, paper_id)
        with zotero.Zotero(settings.data_dir, app.state.zotero_url) as client:
            client.server_id()
            return {"key": client.find(paper)}

    @app.post("/api/papers/{paper_id}/zotero")
    def zotero_save(db: Db, paper_id: int):
        paper = required_paper(db, paper_id)
        with zotero.Zotero(settings.data_dir, app.state.zotero_url) as client:
            key, created = client.save(paper)
        return {"key": key, "created": created}

    @app.exception_handler(zotero.ZoteroError)
    async def zotero_failed(request: Request, exc: zotero.ZoteroError):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    def ris_file(papers: list[Paper], name: str) -> Response:
        return Response(
            to_ris(papers),
            media_type="application/x-research-info-systems",
            headers={"Content-Disposition": f'attachment; filename="{name}.ris"'},
        )

    @app.get("/papers/{paper_id}.ris")
    def ris_one(db: Db, paper_id: int):
        return ris_file([required_paper(db, paper_id)], f"paper-{paper_id}")

    @app.get("/worth-reading.ris")
    def ris_worth_reading(db: Db, rater: feedback.Rater = "user"):
        rows = db.all(
            "SELECT paper_id FROM latest_feedback WHERE worth_reading = 1 AND rater = ? ORDER BY id",
            (rater,),
        )
        return ris_file(get_papers(db, [r["paper_id"] for r in rows]), "worth-reading")

    @app.exception_handler(404)
    async def not_found(request: Request, exc: HTTPException):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": exc.detail}, status_code=404)
        return page(request, "not_found.html", status_code=404, nav="")

    return app
