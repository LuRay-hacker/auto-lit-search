"""研究提案與推薦成效頁的資料整理。"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autolit.core import Database

METHODS = {
    "current": "目前版本",
    "preference": "從你的標記學到的偏好",
    "vector": "只比對語意",
    "bm25": "只比對關鍵字",
}


class DecisionIn(BaseModel):
    """只需傳入要改的欄位。status 傳入 null 代表取消決定。"""

    model_config = ConfigDict(extra="forbid")

    status: Literal["adopted", "kept", "rejected"] | None = None
    note: str | None = Field(None, max_length=5000)


def proposals(db: Database) -> list[dict[str, Any]]:
    """尚未決定的排在前面，其餘由新到舊。"""
    rows = db.all("SELECT * FROM proposals ORDER BY status <> 'pending', id DESC")
    return [
        {**dict(row), "body": json.loads(row["body"]), "note": row["user_note"]} for row in rows
    ]


def decide(db: Database, proposal_id: int, change: DecisionIn) -> dict[str, Any] | None:
    sent = change.model_dump(exclude_unset=True)
    with db.tx():
        if "status" in sent:
            status = sent["status"] or "pending"
            db.execute(
                "UPDATE proposals SET status = :status, decided_at = CASE :status "
                "WHEN 'pending' THEN NULL ELSE strftime('%Y-%m-%dT%H:%M:%SZ', 'now') END "
                "WHERE id = :id AND status <> :status",
                {"status": status, "id": proposal_id},
            )
        if "note" in sent:
            note = (sent["note"] or "").strip() or None
            db.execute("UPDATE proposals SET user_note = ? WHERE id = ?", (note, proposal_id))
        row = db.one("SELECT status, user_note FROM proposals WHERE id = ?", (proposal_id,))
    return {"status": row["status"], "note": row["user_note"]} if row else None


def versions(db: Database) -> list[dict[str, Any]]:
    """排序版本。比較還沒完成時只給進度，不給勝負，避免太早下結論。"""
    from autolit import iterate

    items = []
    for row in db.all("SELECT * FROM ranker_versions ORDER BY id DESC"):
        item = dict(row)
        if row["status"] == "candidate":
            result = iterate.comparison(db, row["id"])
            item["progress"] = f"{result['comparisons']} / {result['needed']}"
        items.append(item)
    return items
