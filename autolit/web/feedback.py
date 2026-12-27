"""標記的讀寫。feedback 只新增不修改，每筆都是該論文的完整狀態。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autolit.core import Database

FIELDS = ("worth_reading", "novelty", "extension", "reading_state", "reason", "note")


class FeedbackIn(BaseModel):
    """只需傳入要改的欄位；明確傳入 null 代表清除。"""

    model_config = ConfigDict(extra="forbid")

    context: Literal["calibration", "weekly"]
    run_id: int | None = None
    worth_reading: bool | None = None
    novelty: int | None = Field(None, ge=0, le=2)
    extension: int | None = Field(None, ge=0, le=2)
    reading_state: Literal["later", "read"] | None = None
    reason: str | None = Field(None, max_length=200)
    note: str | None = Field(None, max_length=5000)


def state(db: Database, paper_id: int) -> dict[str, Any]:
    row = db.one("SELECT * FROM latest_feedback WHERE paper_id = ?", (paper_id,))
    return {name: row[name] if row else None for name in FIELDS}


def save(db: Database, paper_id: int, change: FeedbackIn) -> dict[str, Any]:
    """併入最新狀態後新增一筆。沒有變化就不寫入，重複點擊不會留下多餘紀錄。"""
    sent = change.model_dump(exclude_unset=True, include=set(FIELDS))
    if isinstance(sent.get("worth_reading"), bool):
        sent["worth_reading"] = int(sent["worth_reading"])
    for name in ("reason", "note"):
        if name in sent:
            sent[name] = (sent[name] or "").strip() or None
    with db.tx():
        old = state(db, paper_id)
        new = {**old, **sent}
        if new != old:
            columns = ", ".join(FIELDS)
            marks = ", ".join(f":{name}" for name in FIELDS)
            db.execute(
                f"INSERT INTO feedback (paper_id, run_id, context, {columns}) "
                f"VALUES (:paper_id, :run_id, :context, {marks})",
                {**new, "paper_id": paper_id, "run_id": change.run_id, "context": change.context},
            )
    return new
