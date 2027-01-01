"""經典論文：人工挑選、逐篇查證過的舊論文。只供查閱，不評分、不審核，也不進每日推薦。

清單是 data/classics.json，不放進儲存庫。標記記在 paper_sources（來源代碼是 CLASSIC），可以整批移除。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter

from autolit.core import CLASSIC, Database, Paper, Settings, upsert_paper


class Classic(BaseModel):
    """清單中的一篇。why_zh 說明為什麼是經典，cited_here 是挑選時論文庫中有幾篇引用它。"""

    key: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    why_zh: str = Field(min_length=1)
    cited_here: int | None = None
    paper: Paper


def list_path(settings: Settings) -> Path:
    return settings.data_dir / "classics.json"


def load(path: Path) -> list[Classic]:
    return TypeAdapter(list[Classic]).validate_json(path.read_text(encoding="utf-8"))


def add(db: Database, classics: list[Classic]) -> dict[str, int]:
    """整批加入，中途失敗時全部還原。可以重跑，已加入的只更新說明與順序。"""
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    with db.tx():
        for place, item in enumerate(classics, 1):
            row = db.one(
                "SELECT raw FROM paper_sources WHERE source = ? AND external_id = ?",
                (CLASSIC, item.key),
            )
            raw: dict[str, Any] = {
                **item.model_dump(exclude={"key", "paper"}),
                "place": place,
                # 移除時只刪除因為這份清單才收錄的論文。
                "added": bool(row and json.loads(row["raw"])["added"]),
            }
            paper_id, outcome = upsert_paper(
                db, item.paper, source=CLASSIC, external_id=item.key, raw=raw
            )
            counts[outcome] += 1
            if outcome == "inserted":
                # 不管日期，一律放在舊論文庫。
                db.execute("UPDATE papers SET backlog = 1 WHERE id = ?", (paper_id,))
                db.execute(
                    "UPDATE paper_sources SET raw = json_set(raw, '$.added', json('true')) "
                    "WHERE source = ? AND external_id = ?",
                    (CLASSIC, item.key),
                )
    return counts


def remove(db: Database) -> dict[str, int]:
    """整批移除。使用者標記過的保留原樣；清單加入前就有，或其他來源也收錄的，只拿掉標記。"""
    counts = {"deleted": 0, "untagged": 0, "kept": 0}
    with db.tx():
        rows = db.all(
            "SELECT s.paper_id, json_extract(s.raw, '$.added') AS added, "
            "EXISTS (SELECT 1 FROM feedback f WHERE f.paper_id = s.paper_id) AS marked, "
            "EXISTS (SELECT 1 FROM paper_sources o WHERE o.paper_id = s.paper_id "
            "AND o.source <> s.source) AS shared FROM paper_sources s WHERE s.source = ?",
            (CLASSIC,),
        )
        for row in rows:
            if row["marked"]:
                counts["kept"] += 1
            elif row["added"] and not row["shared"]:
                db.execute("DELETE FROM papers WHERE id = ?", (row["paper_id"],))
                counts["deleted"] += 1
            else:
                db.execute(
                    "DELETE FROM paper_sources WHERE source = ? AND paper_id = ?",
                    (CLASSIC, row["paper_id"]),
                )
                counts["untagged"] += 1
    return counts


def by_topic(db: Database) -> dict[str, int]:
    """每個主題有幾篇，依清單順序。"""
    rows = db.all(
        "SELECT json_extract(raw, '$.topic') AS topic, count(*) AS n FROM paper_sources "
        "WHERE source = ? GROUP BY 1 ORDER BY min(json_extract(raw, '$.place'))",
        (CLASSIC,),
    )
    return {row["topic"]: row["n"] for row in rows}
