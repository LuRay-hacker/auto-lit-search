"""論文的讀寫與去重。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from typing import Literal

from autolit.core.db import Database
from autolit.core.models import Paper, PubStatus
from autolit.core.text import author_key, title_key

_IDS = ("doi", "arxiv_id", "acl_id", "openalex_id")
_FIELDS = tuple(name for name in Paper.model_fields if name != "id")
_CHILDREN = (
    "paper_sources", "embeddings", "run_candidates", "evaluations",
    "recommendations", "feedback", "calibration_items",
)  # fmt: skip


def _from_row(row: sqlite3.Row) -> Paper:
    data = {name: row[name] for name in ("id", *_FIELDS)}
    data["authors"] = json.loads(data["authors"])
    return Paper(**data)


def get_paper(db: Database, paper_id: int) -> Paper | None:
    row = db.one("SELECT * FROM papers WHERE id = ?", (paper_id,))
    return _from_row(row) if row else None


def get_papers(db: Database, paper_ids: Iterable[int]) -> list[Paper]:
    """依傳入順序回傳，略過不存在的編號。"""
    return [paper for pid in paper_ids if (paper := get_paper(db, pid))]


def _find_matches(db: Database, paper: Paper) -> list[Paper]:
    found: dict[int, Paper] = {}
    for name in _IDS:
        if value := getattr(paper, name):
            for row in db.all(f"SELECT * FROM papers WHERE {name} = ?", (value,)):
                found[row["id"]] = _from_row(row)
    first = author_key(paper.authors[0]) if paper.authors else ""
    if first:
        rows = db.all(
            "SELECT * FROM papers WHERE title_key = ? AND first_author_key = ?",
            (title_key(paper.title), first),
        )
        for row in rows:
            other = _from_row(row)
            # 同名同作者但識別碼互相矛盾時，視為不同論文。
            if not _conflicts(paper, other):
                found.setdefault(row["id"], other)
    return [found[key] for key in sorted(found)]


def _conflicts(a: Paper, b: Paper) -> bool:
    return any(
        getattr(a, n) and getattr(b, n) and getattr(a, n) != getattr(b, n)
        for n in ("doi", "arxiv_id", "acl_id")
    )


def _combine(old: Paper, new: Paper) -> Paper:
    """補上缺少的欄位；發表狀態只升不降，會議資訊跟著較可信的一方。"""
    merged = old.model_copy()
    for name in _FIELDS:
        value = getattr(new, name)
        if value not in (None, "", []) and getattr(old, name) in (None, "", []):
            setattr(merged, name, value)
    if new.pub_status.rank > old.pub_status.rank:
        merged.pub_status = new.pub_status
        for name in ("venue", "year", "published_at", "pub_evidence", "landing_url"):
            if getattr(new, name) is not None:
                setattr(merged, name, getattr(new, name))
    if new.citations is not None:
        merged.citations = new.citations
    return merged


def _values(paper: Paper) -> dict[str, object]:
    values = paper.model_dump(mode="json", exclude={"id"})
    values["authors"] = json.dumps(paper.authors, ensure_ascii=False)
    values["title_key"] = title_key(paper.title)
    values["first_author_key"] = author_key(paper.authors[0]) if paper.authors else ""
    return values


def _absorb(db: Database, keep: int, drop: int) -> None:
    """把重複論文的紀錄移到保留的那筆，再刪除重複論文。"""
    for table in _CHILDREN:
        # 兩筆都有同一種紀錄時，保留原有的，另一筆隨論文一起刪除。
        db.execute(f"UPDATE OR IGNORE {table} SET paper_id = ? WHERE paper_id = ?", (keep, drop))
    db.execute("DELETE FROM papers WHERE id = ?", (drop,))


def upsert_paper(
    db: Database,
    paper: Paper,
    *,
    source: str,
    external_id: str,
    raw: dict | None = None,
) -> tuple[int, Literal["inserted", "updated", "unchanged"]]:
    """寫入論文並去重。同一來源的同一筆資料可以重複寫入。"""
    with db.tx():
        matches = _find_matches(db, paper)
        known = db.one(
            "SELECT paper_id FROM paper_sources WHERE source = ? AND external_id = ?",
            (source, external_id),
        )
        if known and all(m.id != known["paper_id"] for m in matches):
            matches.append(get_paper(db, known["paper_id"]))
            matches.sort(key=lambda m: m.id)

        if not matches:
            values = _values(paper)
            columns = ", ".join(values)
            marks = ", ".join(f":{name}" for name in values)
            paper_id = db.execute(
                f"INSERT INTO papers ({columns}) VALUES ({marks})", values
            ).lastrowid
            outcome = "inserted"
        else:
            original, *duplicates = matches
            paper_id = original.id
            merged = original
            for duplicate in duplicates:
                merged = _combine(merged, duplicate)
                _absorb(db, paper_id, duplicate.id)
            merged = _combine(merged, paper)
            outcome = "unchanged"
            if merged != original or duplicates:
                values = _values(merged)
                sets = ", ".join(f"{name} = :{name}" for name in values)
                db.execute(
                    f"UPDATE papers SET {sets}, "
                    "updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = :id",
                    {**values, "id": paper_id},
                )
                outcome = "updated"

        db.execute(
            "INSERT INTO paper_sources (source, external_id, paper_id, raw) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (source, external_id) DO UPDATE SET paper_id = excluded.paper_id, "
            "raw = excluded.raw, fetched_at = excluded.fetched_at",
            (
                source,
                external_id,
                paper_id,
                json.dumps(raw, ensure_ascii=False) if raw is not None else None,
            ),
        )
    return paper_id, outcome


__all__ = ["PubStatus", "get_paper", "get_papers", "upsert_paper"]
