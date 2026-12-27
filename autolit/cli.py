"""指令入口。只負責解析參數與顯示結果，邏輯放在各模組。"""

from __future__ import annotations

import sys
from datetime import datetime
from typing import Annotated

import typer

from autolit.core import LLMError, load_settings, open_db

app = typer.Typer(no_args_is_help=True, help="AI 論文搜索與推薦系統", add_completion=False)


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
    from autolit import llm, ranking

    settings = load_settings()
    with open_db(settings) as db:
        run_id = ranking.recommend(
            db,
            settings,
            llm.get_llm(settings, "primary"),
            depth="deep" if deep else "abstract",
            limit=settings.funnel.weekly,
        )
    typer.echo(f"推薦完成（第 {run_id} 次執行）。執行 autolit serve 查看。")


@app.command()
def serve() -> None:
    """啟動本機網頁。"""
    import uvicorn

    from autolit import web

    settings = load_settings()
    typer.echo(f"請開啟 http://{settings.web.host}:{settings.web.port}")
    uvicorn.run(web.create_app(settings), host=settings.web.host, port=settings.web.port)


@app.command()
def weekly(
    if_due: Annotated[bool, typer.Option("--if-due", help="未滿一週時不執行，供排程使用")] = False,
) -> None:
    """執行一次每週流程。中斷後再次執行會續跑。"""
    from autolit import iterate

    settings = load_settings()
    if if_due:
        with open_db(settings) as db:
            if not iterate.due(db, settings):
                typer.echo("距離上次未滿一週，這次不執行。")
                return
    try:
        run_id = iterate.run_weekly(settings)
    except iterate.AlreadyRunning as exc:
        typer.echo(str(exc))
        return
    typer.echo(f"每週流程完成（第 {run_id} 次執行）。執行 autolit serve 查看。")


@app.command()
def evaluate() -> None:
    """用標記回測目前的排序。"""
    from autolit import iterate

    settings = load_settings()
    with open_db(settings) as db:
        for name, value in iterate.evaluate(db, settings).items():
            typer.echo(f"{name}: {value}")


@app.command("compare-models")
def compare_models() -> None:
    """用標記過的論文比較主分析與複查模型。會消耗兩邊的額度。"""
    from autolit import iterate

    settings = load_settings()
    with open_db(settings) as db:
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
def propose(count: Annotated[int, typer.Option(min=1, help="提案數量")] = 3) -> None:
    """整理研究方向提案。"""
    from autolit import iterate, llm

    settings = load_settings()
    with open_db(settings) as db:
        ids = iterate.propose_directions(db, settings, llm.get_llm(settings, "primary"), count)
    typer.echo(f"已新增 {len(ids)} 個提案，等待你決定。")


@app.command()
def doctor() -> None:
    """檢查模型工具、登入狀態與剩餘額度。"""
    from autolit import llm

    settings = load_settings()
    healthy = True
    for role, label in (("primary", "主分析"), ("reviewer", "複查")):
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


def main() -> None:
    # Windows 主控台預設編碼可能印不出中文。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        app()
    except (LLMError, NotImplementedError) as exc:
        typer.echo(f"無法完成：{exc}", err=True)
        sys.exit(1)
