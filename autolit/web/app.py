"""網頁路由。只供本機使用。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

from autolit.core import Database, Paper, Settings, get_paper, get_papers, open_db, quote_in_text
from autolit.web import feedback, iteration, zotero
from autolit.web.ris import to_ris

HERE = Path(__file__).parent
LOOPBACK = ("127.0.0.1", "localhost")
CSP = (
    "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


def _local_time(value: str | None) -> str:
    if not value:
        return ""
    moment = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone()
    return f"{moment.year} 年 {moment.month} 月 {moment.day} 日 {moment:%H:%M}"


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
    notes = json.loads(row["result"])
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
    """說明排序依據。只從專家代評學到的結果，不能說成使用者的偏好。"""
    preference = json.loads(params or "{}").get("preference")
    if not preference:
        return "依評分推薦"
    raters = preference.get("raters") or {}
    if "expert" not in raters:
        return "符合偏好"
    return "符合你和專家的標記" if "user" in raters else "符合專家標記"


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
    # 啟動時就載入全部畫面檔。否則更新程式後，執行中的舊程式會讀到新畫面而出錯。
    templates.env.auto_reload = False
    for name in templates.env.list_templates():
        templates.env.get_template(name)
    templates.env.globals["asset_version"] = int(
        max(path.stat().st_mtime for path in (HERE / "static").iterdir())
    )

    app.state.settings = settings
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
        runs = db.all(
            "SELECT * FROM runs WHERE status = 'done' AND id IN "
            "(SELECT run_id FROM recommendations) ORDER BY id DESC"
        )
        run = next((r for r in runs if run_id in (None, r["id"])), None)
        if run_id is not None and run is None:
            raise HTTPException(404, "找不到這份推薦清單")
        cards = []
        for row in db.all(
            "SELECT * FROM recommendations WHERE run_id = ? ORDER BY position",
            (run["id"] if run else None,),
        ):
            paper = get_paper(db, row["paper_id"])
            cards.append(
                {
                    "paper": paper,
                    "rec": row,
                    "evidence": _evidence(row["evidence"], paper),
                    "state": feedback.state(db, paper.id),
                    "expert": feedback.state(db, paper.id, "expert"),
                    "reading": _reading(db, run, row),
                }
            )
        # 以整份清單使用的版本判斷，不逐篇查版本，避免透露是哪一版選的。
        version = db.one(
            "SELECT params FROM ranker_versions WHERE id = ?",
            (run["ranker_version_id"] if run else None,),
        )
        latest = db.one("SELECT * FROM runs ORDER BY id DESC LIMIT 1")
        return page(
            request,
            "recommendations.html",
            nav="home",
            run=run,
            runs=runs,
            cards=cards,
            ranked_label=_ranked_label(version["params"] if version else None),
            full=sum(c["reading"] is not None for c in cards),
            marked=sum(c["state"]["worth_reading"] is not None for c in cards),
            # 新的一次還沒完成時要說明，避免把舊清單當成最新結果。
            unfinished=latest if latest and latest["status"] != "done" else None,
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
            # 專家作業時不需要看到這些；使用者則要知道已有代評，不必重標。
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
        return page(request, "proposals.html", nav="proposals", items=iteration.proposals(db))

    @app.post("/api/proposals/{proposal_id}")
    def decide(db: Db, proposal_id: int, change: iteration.DecisionIn):
        result = iteration.decide(db, proposal_id, change)
        if result is None:
            raise HTTPException(404, "找不到這個提案")
        return result

    @app.get("/quality", response_class=HTMLResponse)
    def quality(request: Request, db: Db):
        return page(request, "quality.html", nav="quality", versions=iteration.versions(db))

    @app.get("/quality/evaluation", response_class=HTMLResponse)
    def evaluation(request: Request, db: Db):
        # 回測要算幾秒，所以由網頁另外載入。
        from autolit import iterate
        from autolit.ranking.errors import RankingError

        try:
            report = iterate.evaluate(db, settings)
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
                    ("你標記為值得讀", "user", 1),
                    ("你標記為不值得讀", "user", 0),
                    ("只有補充意見", "user", None),
                    ("專家代評為值得讀", "expert", 1),
                    ("專家代評為不值得讀", "expert", 0),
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
