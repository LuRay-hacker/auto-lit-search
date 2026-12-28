"""論文的讀寫與去重。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Literal

from autolit.core.db import Database
from autolit.core.models import Paper, PubStatus
from autolit.core.text import author_key, says_withdrawn, title_key

_IDS = ("doi", "arxiv_id", "acl_id", "openalex_id")
_FIELDS = tuple(name for name in Paper.model_fields if name != "id")
# 收錄時發布未滿這麼多天算新論文；會議名單公布後這段時間內收錄的也算。
_FRESH = timedelta(days=30)
_ANNOUNCED = timedelta(days=14)
_JOURNALS = {
    "TACL", "Computational Linguistics", "JMLR", "TOIS", "TKDE", "TPAMI", "TNNLS",
    "Artificial Intelligence",
}  # fmt: skip
_CHILDREN = (
    "paper_sources", "embeddings", "run_candidates", "evaluations",
    "recommendations", "feedback", "calibration_items", "proposal_matches",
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


def withdrawn_papers(db: Database) -> set[int]:
    """作者或 arXiv 已撤回的預印本。另有正式發表版本的不算。"""
    rows = db.all(
        "SELECT s.paper_id, s.raw FROM paper_sources s JOIN papers p ON p.id = s.paper_id "
        "WHERE s.source = 'arxiv' AND p.pub_status <> 'published' AND s.raw LIKE '%withdrawn%'"
    )
    raws = [(row["paper_id"], json.loads(row["raw"])) for row in rows]
    return {pid for pid, raw in raws if raw.get("withdrawn") or says_withdrawn(raw.get("comment"))}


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


def _same_paper(a: Paper, b: Paper) -> bool:
    """兩筆既有論文能否合併。來源偶爾會標錯識別碼，所以還要標題或第一作者相符。"""
    if _conflicts(a, b):
        return False
    authors = [author_key(p.authors[0]) if p.authors else "" for p in (a, b)]
    return title_key(a.title) == title_key(b.title) or (authors[0] == authors[1] != "")


def _without_ids_of(paper: Paper, others: list[Paper]) -> Paper:
    """拿掉已屬於另一篇論文的識別碼。"""
    taken = {n: None for n in _IDS for m in others if getattr(paper, n) == getattr(m, n)}
    return paper.model_copy(update=taken)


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


def _is_backlog(db: Database, paper: Paper, source: str) -> bool:
    """第一次收錄時決定屬於舊論文庫還是每日新論文，之後不再改變。

    發布未滿 30 天，或剛公布的會議名單，算新論文。
    """
    today = datetime.now(UTC).date()
    if paper.published_at and paper.published_at >= today - _FRESH:
        return False
    if paper.pub_status is not PubStatus.PUBLISHED:
        return paper.published_at is not None
    if not paper.year or paper.year < today.year - 1:
        return True
    if paper.published_at is None and paper.year == today.year and _is_journal(paper.venue):
        # 期刊整年陸續刊登，常只有年份。
        return False
    edition = db.one(
        "SELECT first_seen FROM editions WHERE source = ? AND venue = ? AND year = ?",
        (source, paper.venue, paper.year),
    )
    # 名單可能分幾次補齊，公布後兩週內收錄的都算。
    return edition is None or edition[0] < f"{today - _ANNOUNCED:%Y-%m-%dT%H:%M:%SZ}"


def _is_journal(venue: str | None) -> bool:
    return venue is not None and venue.rsplit(" ", 1)[0] in _JOURNALS


def _note_edition(db: Database, paper: Paper, source: str) -> None:
    if paper.pub_status is PubStatus.PUBLISHED and paper.venue and paper.year:
        db.execute(
            "INSERT OR IGNORE INTO editions (source, venue, year) VALUES (?, ?, ?)",
            (source, paper.venue, paper.year),
        )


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
        _note_edition(db, paper, source)
        backlog = _is_backlog(db, paper, source)
        matches = _find_matches(db, paper)
        known = db.one(
            "SELECT paper_id FROM paper_sources WHERE source = ? AND external_id = ?",
            (source, external_id),
        )
        # 識別碼相同，但標題不同、其他識別碼又互相矛盾，視為來源標錯，不當成同一篇。
        wrong = [
            m
            for m in matches
            if _conflicts(paper, m)
            and title_key(paper.title) != title_key(m.title)
            and not (known and m.id == known["paper_id"])
        ]
        matches = [m for m in matches if m not in wrong]
        if known and all(m.id != known["paper_id"] for m in matches):
            matches.append(get_paper(db, known["paper_id"]))
            matches.sort(key=lambda m: m.id)

        if not matches:
            paper = _without_ids_of(paper, wrong)
            values = {**_values(paper), "backlog": int(backlog)}
            columns = ", ".join(values)
            marks = ", ".join(f":{name}" for name in values)
            paper_id = db.execute(
                f"INSERT INTO papers ({columns}) VALUES ({marks})", values
            ).lastrowid
            outcome = "inserted"
        else:
            # 標題相同的優先，其餘依編號。
            key = title_key(paper.title)
            matches.sort(key=lambda m: (title_key(m.title) != key, m.id))
            duplicates = [m for m in matches[1:] if _same_paper(matches[0], m)]
            others = [m for m in matches[1:] if m not in duplicates]
            # 保留編號最小的一筆，既有的連結才不會變動。
            original, *duplicates = sorted([matches[0], *duplicates], key=lambda m: m.id)
            paper_id = original.id
            paper = _without_ids_of(paper, [*others, *wrong])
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


__all__ = ["PubStatus", "get_paper", "get_papers", "upsert_paper", "withdrawn_papers"]
