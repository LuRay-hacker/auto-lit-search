"""論文庫：搜尋收錄的所有論文，並說明為什麼沒有推薦。只讀取，不影響推薦。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict

from autolit.core import Database, PubStatus, get_paper, withdrawn_papers
from autolit.core.day import day_of
from autolit.web import feedback

PAGE_SIZE = 50
STAGES = {"prefilter": "初篩", "abstract": "摘要評估", "deep": "全文分析", "select": "最後挑選"}
# 使用者自己的最新閱讀狀態。
_READING = (
    "SELECT paper_id, reading_state FROM feedback WHERE id IN "
    "(SELECT max(id) FROM feedback WHERE rater = 'user' GROUP BY paper_id) "
    "AND reading_state IS NOT NULL"
)


class Filters(BaseModel):
    """網址參數。空字串代表不篩選。"""

    model_config = ConfigDict(extra="ignore")

    q: str = ""
    venue: str = ""
    status: Literal["", "preprint", "claimed", "published"] = ""
    since: str = ""
    until: str = ""
    recommended: Literal["", "yes", "no"] = ""
    list: Literal["", "later", "read"] = ""
    page: int = 1


def _fts(text: str) -> str:
    """把輸入轉成 FTS5 查詢。每個詞都加引號，輸入的符號不會被當成語法。"""
    words = [word for word in re.split(r"\s+", text) if re.search(r"\w", word)]
    return " ".join('"' + word.replace('"', '""') + '"*' for word in words)


def _identifiers(text: str) -> dict[str, str]:
    """從編號或網址取出 arXiv 編號與 DOI，找不到時是空字串。版本號（v2）不影響結果。"""
    text = unquote(text.strip())
    if "://" in text:
        text = re.split(r"[?#]", text)[0]
    doi = re.search(r"10\.\d{4,9}/\S+", text)
    arxiv = re.search(
        r"(?i)(?:^|arxiv[:.]|arxiv\.org/\w+/)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]+)?/\d{7})"
        r"(?:v\d+)?(?:\.pdf)?/?$",
        text,
    )
    return {
        "doi": doi.group().rstrip("/.,") if doi else "",
        "arxiv": arxiv.group(1) if arxiv else "",
    }


def _where(filters: Filters) -> tuple[str, dict[str, Any]]:
    clauses, values = ["1"], filters.model_dump()
    if query := filters.q.strip():
        values |= {"fts": _fts(query), **_identifiers(query)}
        matches = ["p.arxiv_id = :arxiv COLLATE NOCASE", "p.doi = :doi COLLATE NOCASE"]
        if values["fts"]:
            matches.append("p.id IN (SELECT rowid FROM papers_fts WHERE papers_fts MATCH :fts)")
        clauses.append(f"({' OR '.join(matches)})")
    if filters.venue:
        clauses.append("p.venue = :venue")
    if filters.status:
        clauses.append("p.pub_status = :status")
    # 只有年份的論文，那一年和篩選範圍有重疊就列出。
    if filters.since:
        clauses.append("coalesce(p.published_at, p.year || '-12-31') >= :since")
    if filters.until:
        clauses.append("coalesce(p.published_at, p.year || '-01-01') <= :until")
    if filters.recommended:
        exists = "EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id)"
        clauses.append(exists if filters.recommended == "yes" else f"NOT {exists}")
    if filters.list:
        clauses.append(f"p.id IN (SELECT paper_id FROM ({_READING}) WHERE reading_state = :list)")
    return " AND ".join(clauses), values


def search(db: Database, filters: Filters, primary: str) -> dict[str, Any]:
    """primary 是主分析模型的提供者，例如 codex。"""
    where, values = _where(filters)
    total = db.one(f"SELECT count(*) FROM papers p WHERE {where}", values)[0]
    pages = max(1, -(-total // PAGE_SIZE))
    page = min(max(filters.page, 1), pages)
    order = "coalesce(p.published_at, p.year || '-00-00') DESC, p.id DESC"
    if values.get("fts"):
        # 相關度高的在前，標題比摘要重要。用編號查到的論文排最前面。
        order = (
            "(SELECT bm25(papers_fts, 5.0, 1.0) FROM papers_fts "
            f"WHERE papers_fts MATCH :fts AND rowid = p.id) ASC NULLS FIRST, {order}"
        )
    rows = db.all(
        f"SELECT p.id FROM papers p WHERE {where} ORDER BY {order} LIMIT :limit OFFSET :offset",
        {**values, "limit": PAGE_SIZE, "offset": (page - 1) * PAGE_SIZE},
    )
    withdrawn = withdrawn_papers(db)
    return {
        "total": total,
        "page": page,
        "pages": pages,
        "items": [_item(db, row["id"], row["id"] in withdrawn, primary) for row in rows],
    }


def _item(db: Database, paper_id: int, withdrawn: bool, primary: str) -> dict[str, Any]:
    paper = get_paper(db, paper_id)
    own, expert = feedback.state(db, paper_id), feedback.state(db, paper_id, "expert")
    picks = db.all(
        "SELECT r.run_id, r.created_at FROM recommendations r JOIN runs ON runs.id = r.run_id "
        "WHERE r.paper_id = ? AND runs.status = 'done' ORDER BY r.id DESC",
        (paper_id,),
    )
    # 複查模型也可能評過同一篇，以主分析模型的最新結果為準，沒有才用其他模型。
    row = db.one(
        "SELECT result FROM evaluations WHERE paper_id = ? AND stage = 'abstract' "
        "ORDER BY provider = ? DESC, id DESC LIMIT 1",
        (paper_id, primary),
    )
    return {
        "paper": paper,
        # 三行：白話說明、論文做了什麼、系統推測。較早的評估只有一行。
        "analysis": json.loads(row["result"])["reason_zh"].split("\n") if row else None,
        "withdrawn": withdrawn,
        "state": own,
        "expert": expert,
        "picks": picks,
        "why_not": None if picks else _why_not(db, paper, own, expert, withdrawn),
    }


def _why_not(
    db: Database, paper: Any, own: dict[str, Any], expert: dict[str, Any], withdrawn: bool
) -> str:
    """這篇為什麼還沒推薦。先說會一直排除的原因，再看最近一次評估。"""
    if withdrawn:
        return "作者或 arXiv 已撤回這篇論文"
    if not paper.abstract:
        return "沒有摘要，系統無法評估"
    if own["worth_reading"] is not None or own["reading_state"]:
        return "你已加入清單或給過意見，系統不會再推薦"
    if expert["worth_reading"] == 0:
        return "AI 專家判斷不值得讀"
    # 版本比較用的紀錄不列入，避免透露是哪一版選的。
    rows = {
        row["stage"]: row
        for row in db.all(
            "SELECT c.stage, c.kept, c.reason, runs.started_at FROM run_candidates c "
            "JOIN runs ON runs.id = c.run_id WHERE c.paper_id = :id AND c.run_id = "
            "(SELECT max(run_id) FROM run_candidates WHERE paper_id = :id)",
            {"id": paper.id},
        )
    }
    stage = next((name for name in reversed(STAGES) if name in rows), None)
    if stage is None:
        return "還沒輪到評估"
    # 原因裡的「今天」是指評估當天，所以要附上日期。
    day = day_of(datetime.fromisoformat(rows[stage]["started_at"]))
    where = f"{day.month} 月 {day.day} 日{STAGES[stage]}"
    if rows[stage]["kept"]:
        return f"{where}通過，但那次流程沒有完成"
    return f"{where}：{rows[stage]['reason'] or '沒有入選'}"


def options(db: Database) -> dict[str, Any]:
    """篩選選單與各清單的篇數。"""
    counts = {
        row["reading_state"]: row["n"]
        for row in db.all(f"SELECT reading_state, count(*) AS n FROM ({_READING}) GROUP BY 1")
    }
    return {
        "venues": [
            row["venue"]
            for row in db.all(
                "SELECT venue FROM papers WHERE venue IS NOT NULL GROUP BY venue "
                "ORDER BY count(*) DESC, venue"
            )
        ],
        "statuses": [(status.value, status.label) for status in PubStatus],
        "total": db.one("SELECT count(*) FROM papers")[0],
        "later": counts.get("later", 0),
        "read": counts.get("read", 0),
    }
