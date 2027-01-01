"""評估結果的存取、引句核對與平行執行。各評估階段共用。"""

from __future__ import annotations

import json
import random
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from autolit.core import Database, LLMProvider, Settings, open_db, quote_in_text

PARALLEL = 3
# 換算兩個模型的尺度至少要幾篇兩邊都評過的論文，以及一次重評幾篇。
MIN_LINKS = 20
_LINKS = 30
_SCALES = ("relevance", "novelty", "extension")


def load(
    db: Database,
    stage: str,
    llm: LLMProvider,
    version: str,
    paper_ids: list[int],
    first: str | None = None,
    also: tuple[str, ...] = (),
) -> dict[int, dict[str, Any]]:
    """已完成的評估。first 是優先採用的另一個來源，用在初篩與主分析模型不同時。

    also 是其他來源，只補上沒有結果的論文。
    """
    rows = db.all(
        "SELECT paper_id, result FROM evaluations WHERE stage = ? AND provider = ? "
        "AND model = ? AND prompt_version = ?",
        (stage, llm.name, llm.model, version),
    )
    wanted = set(paper_ids)
    found = {r["paper_id"]: json.loads(r["result"]) for r in rows if r["paper_id"] in wanted}
    if stage == "abstract" and len(found) < len(wanted):
        found |= _from_other_models(db, llm, version, wanted - set(found))
    if first and first != llm.name:
        rows = db.all(
            "SELECT paper_id, result FROM evaluations WHERE stage = ? AND provider = ? "
            "AND prompt_version = ? ORDER BY id",
            (stage, first, version),
        )
        found |= {r["paper_id"]: json.loads(r["result"]) for r in rows if r["paper_id"] in wanted}
    if also and len(found) < len(wanted):
        rows = db.all(
            "SELECT paper_id, result FROM evaluations WHERE stage = ? AND prompt_version = ? "
            "AND provider IN (SELECT value FROM json_each(?)) ORDER BY id",
            (stage, version, json.dumps(also)),
        )
        extra = {r["paper_id"]: json.loads(r["result"]) for r in rows if r["paper_id"] in wanted}
        found = extra | found
    return found


def _from_other_models(
    db: Database, llm: LLMProvider, version: str, wanted: set[int]
) -> dict[int, dict[str, Any]]:
    """換模型後沿用舊模型的摘要評估，並依兩個模型都評過的論文換算成目前的尺度。"""
    pairs = _pairs(db, llm, version)
    rows = db.all(
        "SELECT paper_id, model, result FROM evaluations WHERE stage = 'abstract' "
        "AND provider = ? AND model <> ? AND prompt_version = ? ORDER BY id",
        (llm.name, llm.model, version),
    )
    shift: dict[str, dict[str, float]] = {}
    for model, both in pairs.items():
        if len(both) >= MIN_LINKS:
            shift[model] = {
                key: sum(new[key] - old[key] for old, new in both) / len(both) for key in _SCALES
            }
    found = {}
    for row in rows:
        if row["paper_id"] in wanted:
            result = json.loads(row["result"])
            moved = shift.get(row["model"], {})
            found[row["paper_id"]] = result | {
                key: min(10.0, max(0.0, result[key] + value)) for key, value in moved.items()
            }
    return found


def _pairs(db: Database, llm: LLMProvider, version: str) -> dict[str, list[tuple[dict, dict]]]:
    rows = db.all(
        "SELECT a.model, a.result AS old, b.result AS new FROM evaluations a "
        "JOIN evaluations b ON b.paper_id = a.paper_id AND b.stage = a.stage "
        "AND b.provider = a.provider AND b.prompt_version = a.prompt_version AND b.model = ? "
        "WHERE a.stage = 'abstract' AND a.provider = ? AND a.model <> ? AND a.prompt_version = ?",
        (llm.model, llm.name, llm.model, version),
    )
    pairs: dict[str, list[tuple[dict, dict]]] = {}
    for row in rows:
        pairs.setdefault(row["model"], []).append((json.loads(row["old"]), json.loads(row["new"])))
    return pairs


def to_link(db: Database, llm: LLMProvider, version: str) -> list[int]:
    """換模型後要重評的少量論文，用來換算兩個模型的尺度。沒有換模型或已經足夠時是空的。"""
    rows = db.all(
        "SELECT model, group_concat(paper_id) AS ids, count(*) AS n FROM evaluations "
        "WHERE stage = 'abstract' AND provider = ? AND model <> ? AND prompt_version = ? "
        "GROUP BY model",
        (llm.name, llm.model, version),
    )
    pairs = _pairs(db, llm, version)
    chosen: list[int] = []
    for row in rows:
        # 舊評估很少時不值得換算。
        if row["n"] >= 100 and len(pairs.get(row["model"], [])) < MIN_LINKS:
            ids = sorted(int(pid) for pid in row["ids"].split(","))
            chosen += random.Random(row["model"]).sample(ids, _LINKS)
    return chosen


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
