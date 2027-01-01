"""指令入口。只負責解析參數與顯示結果，邏輯放在各模組。"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer

from autolit.core import LLMError, Settings, load_settings, open_db

app = typer.Typer(no_args_is_help=True, help="AI 論文搜索與推薦系統", add_completion=False)
MODES = {"daily": "每日", "weekly": "每週"}


@app.command()
def init() -> None:
    """建立本機資料庫。"""
    settings = load_settings()
    with open_db(settings) as db:
        count = db.one("SELECT count(*) FROM papers")[0]
    typer.echo(f"資料庫已就緒：{settings.db_path}（{count} 篇論文）")


@app.command()
def fetch(
    since: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"], help="起始日期")] = None,
    source: Annotated[list[str] | None, typer.Option(help="只抓指定來源，可重複")] = None,
) -> None:
    """抓取新論文。"""
    from autolit import sources

    settings = load_settings()
    with open_db(settings) as db:
        report = sources.fetch(
            db, settings, since=since.date() if since else None, sources=source or None
        )
    typer.echo(
        f"取得 {report.fetched} 篇：新增 {report.inserted}、更新 {report.updated}、"
        f"略過 {report.skipped}"
    )
    for name, message in report.errors.items():
        typer.echo(f"來源 {name} 失敗：{message}", err=True)
    if report.errors:
        raise typer.Exit(1)


@app.command()
def recommend(
    deep: Annotated[bool, typer.Option("--deep", help="讀全文後再推薦")] = False,
) -> None:
    """產生推薦清單。"""
    from autolit import iterate, llm, ranking

    settings = load_settings()
    with iterate.exclusive(settings), open_db(settings) as db:
        run_id = ranking.recommend(
            db,
            settings,
            llm.get_llm(settings, "primary"),
            depth="deep" if deep else "abstract",
            limit=settings.funnel.weekly,
        )
    typer.echo(f"推薦完成（第 {run_id} 次執行）。執行 autolit serve 查看。")


@app.command("compare-screen")
def compare_screen(
    provider: Annotated[str, typer.Option(help="要測試的初篩來源")] = "antigravity",
    effort: Annotated[list[str], typer.Option(help="要比較的投入程度，可重複指定")] = ["medium"],  # noqa: B006
    count: Annotated[int, typer.Option(help="幾篇論文")] = 50,
) -> None:
    """比較初篩模型和主分析模型的分數。會用掉模型額度，不改變評估結果與設定。"""
    import json

    from autolit import iterate, llm
    from autolit.iterate import blindtest

    settings = load_settings()
    with iterate.exclusive(settings), open_db(settings) as db:
        known = blindtest.screen_sample(db, settings, count)
        for level in effort:
            efforts = {**settings.llm.effort, "screen": level}
            changed = settings.llm.model_copy(update={"screen": provider, "effort": efforts})
            model = llm.screener(settings.model_copy(update={"llm": changed}))
            before = {w.name: w.remaining for w in model.quota()} if provider != "ollama" else {}
            result = blindtest.compare_screen(db, settings, model, known)
            after = {w.name: w.remaining for w in model.quota()} if provider != "ollama" else {}
            result["quota_used"] = {n: round(before[n] - after.get(n, 0), 4) for n in before}
            typer.echo(f"{provider}/{model.model} {level}")
            typer.echo(json.dumps(result, ensure_ascii=False, indent=1))


@app.command()
def serve(
    open_browser: Annotated[bool, typer.Option("--open", help="啟動後開啟瀏覽器")] = False,
) -> None:
    """啟動本機網頁。"""
    import socket
    import threading
    import webbrowser

    import uvicorn

    from autolit import web

    settings = load_settings()
    host, port = settings.web.host, settings.web.port
    url = f"http://{host}:{port}"
    with socket.socket() as probe:
        probe.settimeout(1)
        running = probe.connect_ex((host, port)) == 0
    if running:
        typer.echo(f"網頁已經在執行：{url}")
        if open_browser:
            webbrowser.open(url)
        return
    typer.echo(f"網頁：{url}\n關閉這個視窗就會停止。")
    if open_browser:
        timer = threading.Timer(1.5, webbrowser.open, (url,))
        timer.daemon = True
        timer.start()
    uvicorn.run(web.create_app(settings), host=host, port=port, log_level="warning")


IfDue = Annotated[bool, typer.Option("--if-due", help="還沒到期或沒有網路就不執行，供排程使用")]


@app.command()
def daily(if_due: IfDue = False) -> None:
    """執行一次每日流程：看過新論文的摘要，依排名推薦達到門檻的，每天有上限。中斷後再次執行會續跑。"""
    _run("daily", if_due)


@app.command()
def weekly(if_due: IfDue = False) -> None:
    """執行一次每週流程：完整分析，推薦 10 篇。中斷後再次執行會續跑。"""
    _run("weekly", if_due)


def _run(mode: Literal["daily", "weekly"], if_due: bool) -> None:
    from autolit import iterate

    settings = load_settings()
    if if_due:
        with open_db(settings) as db:
            # 排程一天會檢查很多次，不執行時不留紀錄。
            due = iterate.due(db, settings, mode)
        if not due:
            if mode == "daily":
                _continue_audit(settings)
                _continue_backlog(settings)
            return
        if not iterate.ready(settings):
            return
        typer.echo(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} {MODES[mode]}流程開始")
    try:
        run_id = iterate.run_weekly(settings, mode)
    except iterate.AlreadyRunning as exc:
        typer.echo(str(exc))
        return
    except Exception:
        if if_due:
            _notify(settings, mode)
        raise
    with open_db(settings) as db:
        count = db.one("SELECT count(*) FROM recommendations WHERE run_id = ?", (run_id,))[0]
    typer.echo(f"{MODES[mode]}流程完成，推薦 {count} 篇（第 {run_id} 次執行）。")
    if if_due:
        _notify(settings, mode)


def _continue_backlog(settings: Settings) -> None:
    from autolit import iterate

    try:
        count = iterate.continue_backlog(settings)
    except iterate.AlreadyRunning:
        return
    if count:
        typer.echo(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} 評估了 {count} 篇舊論文")


def _continue_audit(settings: Settings) -> None:
    from autolit import iterate

    try:
        count = iterate.continue_audit(settings)
    except iterate.AlreadyRunning:
        return
    if count:
        typer.echo(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} 審核了 {count} 筆來源與論文")


@app.command("classics")
def classic_papers(
    action: Annotated[Literal["status", "add", "remove"], typer.Argument()] = "status",
) -> None:
    """查看經典論文，依 data/classics.json 加入，或整批移除。"""
    from autolit.sources import classics

    settings = load_settings()
    with open_db(settings) as db:
        if action == "add":
            counts = classics.add(db, classics.load(classics.list_path(settings)))
            typer.echo(
                f"新增 {counts['inserted']} 篇，已有的 {counts['updated'] + counts['unchanged']} 篇"
            )
        elif action == "remove":
            counts = classics.remove(db)
            typer.echo(
                f"刪除 {counts['deleted']} 篇，只拿掉標記 {counts['untagged']} 篇，"
                f"你標記過而保留 {counts['kept']} 篇"
            )
        topics = classics.by_topic(db)
    typer.echo(f"經典論文共 {sum(topics.values())} 篇")
    for topic, count in topics.items():
        typer.echo(f"  {topic}：{count}")


def _notify(settings: Settings, mode: str) -> None:
    """通知失敗不影響流程結果。"""
    from autolit.iterate import notify

    try:
        with open_db(settings) as db:
            notify.after_run(db, settings, mode)
    except Exception as exc:
        typer.echo(f"無法送出通知：{exc}", err=True)


@app.command()
def notify() -> None:
    """送出一則測試通知，確認點開後會開啟網頁。"""
    from autolit.iterate import notify as notices

    notices.show("論文推薦的通知測試", "看得到這則通知就代表設定正常。點這裡開啟網頁。")


@app.command()
def schedule(
    action: Annotated[Literal["on", "off", "status"], typer.Argument()] = "status",
    mode: Annotated[Literal["daily", "weekly"], typer.Option(help="每日或每週")] = "daily",
) -> None:
    """設定自動執行。開機登入後會盡快執行，再執行一次 on 就能切換模式。"""
    from autolit.iterate import notify
    from autolit.iterate import schedule as tasks

    if action == "on":
        tasks.enable(mode)
    elif action == "off":
        tasks.disable()
        notify.unregister()
    state = tasks.status()
    typer.echo(
        f"自動執行：{MODES[state['mode']]}模式，下次檢查 {state['next']}"
        if state
        else "自動執行：未開啟"
    )


@app.command()
def evaluate() -> None:
    """用標記回測目前的排序。"""
    from autolit import iterate

    settings = load_settings()
    with open_db(settings) as db:
        for name, value in iterate.evaluate(db, settings).items():
            typer.echo(f"{name}: {value}")


@app.command()
def judge() -> None:
    """讓 AI 專家判斷近期推薦、還沒判斷過的論文。每日流程會自動執行。"""
    from autolit import iterate

    settings = load_settings()
    with iterate.exclusive(settings), open_db(settings) as db:
        run_id = db.one("SELECT max(id) FROM runs WHERE kind = 'recommend' AND status = 'done'")[0]
        if not run_id:
            typer.echo("還沒有推薦清單。")
            return
        result = iterate.judge_new(db, settings, iterate.choose(db, settings), run_id)
    typer.echo(f"判斷了 {result['judged']} 篇，其中 {result['worth_reading']} 篇值得讀。")


@app.command()
def audit() -> None:
    """審核期刊、會議與論文本身，避開掠奪性與造假的。只審還沒審過的，排程會自動執行。"""
    from autolit import iterate
    from autolit.iterate import audit as audits

    settings = load_settings()
    if not settings.llm.auditor:
        raise typer.BadParameter("沒有設定審核員（llm.auditor）")
    with iterate.exclusive(settings), open_db(settings) as db:
        result = audits.review(db, settings)
        state = audits.progress(db)
    typer.echo(f"來源：這次審核 {result['judged']} 種，還有 {state['waiting']} 篇論文沒審。")
    for verdict, count in state["counts"].items():
        typer.echo(f"  {audits.LABELS[verdict][0]}：{count} 篇")
    typer.echo(
        f"論文本身：這次審核 {result.get('papers', 0)} 篇，還有 {state['papers_waiting']} 篇。"
    )
    for verdict, count in state["papers"].items():
        typer.echo(f"  {audits.PAPER_LABELS[verdict][0]}：{count} 篇")
    if result.get("error"):
        typer.echo(f"中途停止：{result['error']}", err=True)


@app.command("compare-models")
def compare_models() -> None:
    """用標記過的論文比較主分析與 AI 專家的模型。會消耗兩邊的額度。"""
    from autolit import iterate

    settings = load_settings()
    with iterate.exclusive(settings), open_db(settings) as db:
        for name, value in iterate.compare_models(db, settings).items():
            typer.echo(f"{name}: {value}")


@app.command()
def restore(version: Annotated[int, typer.Argument(help="排序版本編號")]) -> None:
    """切換到指定的排序版本。"""
    from autolit import iterate

    with open_db(load_settings()) as db:
        try:
            iterate.activate(db, version)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"目前使用第 {version} 版")


@app.command()
def backup() -> None:
    """立刻備份資料庫。每日流程完成後會自動備份。"""
    from autolit.core import backup as backups

    settings = load_settings()
    with open_db(settings):
        saved = backups.daily(settings.db_path)
    typer.echo(f"已備份 {saved.papers} 篇論文的資料：{saved.path}")


@app.command()
def recover(
    file: Annotated[str | None, typer.Argument(help="檔名、完整路徑或 latest。不填就列出")] = None,
) -> None:
    """用備份還原資料庫。還原前會先保存目前的內容。"""
    from autolit import iterate, sources
    from autolit.core import backup as backups

    settings = load_settings()
    found = backups.available(settings.db_path)
    if file is None:
        for item in found:
            when = f"{item.created_at.astimezone():%Y-%m-%d %H:%M}"
            typer.echo(f"{item.path.name}　{when}　{item.papers} 篇論文")
        typer.echo("還原：uv run autolit recover <檔名>" if found else "還沒有自動備份。")
        return
    if file == "latest":
        # 還原前自動留下的那份是要被取代的內容，不算最新備份。
        usable = [item.path for item in found if item.kind != "before-restore"]
        source = usable[0] if usable else None
    else:
        known = {item.path.name: item.path for item in found}
        source = known.get(file) or Path(file)
    if source is None or not source.is_file():
        raise typer.BadParameter("找不到這份備份，不填檔名可列出全部")
    with iterate.exclusive(settings):
        old = backups.restore(settings.db_path, source)
        with open_db(settings) as db:
            count, latest = db.one(
                "SELECT count(*), (SELECT max(date(started_at)) FROM runs) FROM papers"
            )
        if latest:
            sources.rewind(settings, date.fromisoformat(latest))
    typer.echo(f"已還原 {source.name}，共 {count} 篇論文。")
    if old:
        typer.echo(f"還原前的內容保存在：{old}")


@app.command()
def propose(count: Annotated[int, typer.Option(min=1, help="提案數量")] = 3) -> None:
    """整理研究方向提案。"""
    from autolit import iterate, llm

    settings = load_settings()
    with iterate.exclusive(settings), open_db(settings) as db:
        ids = iterate.propose_directions(db, settings, llm.get_llm(settings, "primary"), count)
    typer.echo(f"已新增 {len(ids)} 個提案，等待你決定。")


@app.command()
def recheck(
    proposal: Annotated[int, typer.Argument(help="提案編號")],
    paper: Annotated[list[str] | None, typer.Option(help="指定要比較的 arXiv 編號，可重複")] = None,
) -> None:
    """重新查核一個研究方向。成立就改寫並保留舊版，不成立只記下原因。"""
    from autolit import llm
    from autolit.iterate import exclusive, proposals

    settings = load_settings()
    with exclusive(settings), open_db(settings) as db:
        model = llm.get_llm(settings, "primary")
        result = proposals.recheck(db, settings, model, proposal, paper)
    typer.echo("已改寫，舊版仍保留。" if result["result"] == "revised" else result["note"])


@app.command()
def doctor() -> None:
    """檢查模型工具、登入狀態與剩餘額度。"""
    from autolit import llm

    settings = load_settings()
    healthy = True
    for role, label in (("primary", "主分析"), ("expert", "AI 專家")):
        if not getattr(settings.llm, role):
            typer.echo(f"{label}：未設定")
            continue
        try:
            provider = llm.get_llm(settings, role)
            windows = provider.quota() if hasattr(provider, "quota") else []
        except LLMError as exc:
            typer.echo(f"{label}：{exc}")
            healthy = False
            continue
        typer.echo(f"{label}：{provider.name}（{provider.model}）")
        for window in windows:
            typer.echo(f"  {window.name}額度剩餘 {window.remaining:.0%}")
    if not healthy:
        raise typer.Exit(1)


def _log_to_file() -> None:
    """排程執行時沒有視窗，結果與錯誤改寫入 data/logs。"""
    folder = load_settings().data_dir / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y-%m}.log"
    sys.stdout = sys.stderr = path.open("a", encoding="utf-8", buffering=1)
    if "--if-due" not in sys.argv:
        print(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(sys.argv[1:])}")


def main() -> None:
    if sys.stdout is None:
        _log_to_file()
    # Windows 主控台預設編碼可能印不出中文。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        app()
    except (NotImplementedError, RuntimeError) as exc:
        typer.echo(f"無法完成：{exc}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
