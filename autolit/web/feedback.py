"""標記的讀寫。feedback 只新增不修改，每筆都是該標記者對該論文的完整狀態。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autolit.core import Database

Rater = Literal["user", "expert"]
FIELDS = ("worth_reading", "novelty", "extension", "reading_state", "reason", "note")


class FeedbackIn(BaseModel):
    """只需傳入要改的欄位；明確傳入 null 代表清除。"""

    model_config = ConfigDict(extra="forbid")

    context: Literal["calibration", "weekly"]
    run_id: int | None = None
    rater: Rater = "user"
    worth_reading: bool | None = None
    novelty: int | None = Field(None, ge=0, le=2)
    extension: int | None = Field(None, ge=0, le=2)
    reading_state: Literal["later", "read"] | None = None
    reason: str | None = Field(None, max_length=500)
    note: str | None = Field(None, max_length=5000)


def state(db: Database, paper_id: int, rater: Rater = "user") -> dict[str, Any]:
    """只看這位標記者自己的狀態。使用者和專家結論相同時，才能各自留下紀錄。"""
    row = db.one(
        "SELECT * FROM feedback WHERE paper_id = ? AND rater = ? ORDER BY id DESC LIMIT 1",
        (paper_id, rater),
    )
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
        old = state(db, paper_id, change.rater)
        new = {**old, **sent}
        if new != old:
            columns = ", ".join(FIELDS)
            marks = ", ".join(f":{name}" for name in FIELDS)
            db.execute(
                f"INSERT INTO feedback (paper_id, run_id, context, rater, {columns}) "
                f"VALUES (:paper_id, :run_id, :context, :rater, {marks})",
                {
                    **new,
                    "paper_id": paper_id,
                    "run_id": change.run_id,
                    "context": change.context,
                    "rater": change.rater,
                },
            )
    return new
