"""評估結果的存取、引句核對與平行執行。各評估階段共用。"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from autolit.core import Database, LLMProvider, Settings, open_db, quote_in_text

PARALLEL = 3


def load(
    db: Database, stage: str, llm: LLMProvider, version: str, paper_ids: list[int]
) -> dict[int, dict[str, Any]]:
    rows = db.all(
        "SELECT paper_id, result FROM evaluations WHERE stage = ? AND provider = ? "
        "AND model = ? AND prompt_version = ?",
        (stage, llm.name, llm.model, version),
    )
    wanted = set(paper_ids)
    return {r["paper_id"]: json.loads(r["result"]) for r in rows if r["paper_id"] in wanted}


def store(
    db: Database,
    stage: str,
    llm: LLMProvider,
    version: str,
    paper_id: int,
    result: dict[str, Any],
) -> None:
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (paper_id, stage, provider, model, prompt_version) DO NOTHING",
        (paper_id, stage, llm.name, llm.model, version, json.dumps(result, ensure_ascii=False)),
    )


def check_quotes(
    quotes: list[str], sources: dict[str, str | None]
) -> tuple[list[dict[str, str]], bool]:
    """核對引句。回傳找得到的依據，以及是否全部找到。sources 依序是名稱與原文。"""
    unique = list(dict.fromkeys(_one_line(q) for q in quotes))
    evidence = []
    for quote in unique:
        for name, text in sources.items():
            if text and quote_in_text(quote, text):
                evidence.append({"quote": quote, "source": name})
                break
    return evidence, len(evidence) == len(unique)


def _one_line(quote: str) -> str:
    """接回 PDF 換行造成的斷字，並把換行改成空白。"""
    return " ".join(re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", quote).split())


def run_parallel[Item, Out](
    settings: Settings, items: list[Item], work: Callable[[Database, Item], Out]
) -> list[Out]:
    """同時處理數項工作，每項各開一個資料庫連線。

    任何一項丟出例外（例如額度用完）就不再開始新的工作；已送出的會等到完成並存檔。
    """
    stop = threading.Event()

    def task(item: Item) -> Out | None:
        if stop.is_set():
            return None
        try:
            with open_db(settings) as db:
                return work(db, item)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        futures = [pool.submit(task, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            stop.set()
            raise
