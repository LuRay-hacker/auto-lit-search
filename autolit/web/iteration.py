"""研究提案與推薦成效頁的資料整理。"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autolit.core import Database, Settings, get_paper, ranker_version, withdrawn_papers
from autolit.core.text import title_key
from autolit.iterate import expert, learning

METHODS = {
    "current": "目前版本",
    "preference": "從判斷學到的偏好",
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
    withdrawn = withdrawn_papers(db)
    return [_proposal(db, row, withdrawn) for row in rows]


def highlights(db: Database, since: str) -> dict[str, Any]:
    """首頁要提醒的研究方向：追蹤中而有相近新研究或已不成立的，以及還沒決定的新提案。"""
    items = proposals(db)
    tracked = [item for item in items if item["status"] in ("adopted", "kept")]
    alerts = []
    for item in tracked:
        recent = [match for match in item["matches"] if match["created_at"] >= since]
        unsound = (item["body"].get("recheck") or {}).get("result") == "unsound"
        if recent or unsound:
            alerts.append({**item, "matches": recent, "unsound": unsound})
    return {
        "tracked": len(tracked),
        "alerts": alerts,
        "pending": [item for item in items if item["status"] == "pending"],
    }


def evaluation_inputs(db: Database, settings: Settings) -> str:
    """回測用到的資料摘要。相同時結果不會變，不必重算。"""
    labels = learning.load_labels(db)
    papers = db.all(
        "SELECT id, title, abstract FROM papers WHERE id IN (SELECT value FROM json_each(?)) "
        "ORDER BY id",
        (json.dumps(sorted(labels)),),
    )
    parts = [
        sorted(labels.items()),
        learning.raters(db),
        sorted(learning.load_evaluations(db, settings, list(labels)).items()),
        [tuple(paper) for paper in papers],
        ranker_version(db, "active").model_dump(mode="json"),
        settings.topics.model_dump(mode="json"),
        settings.embedding.model_dump(mode="json"),
        # 關鍵字的稀有程度依全部論文計算。
        db.one("SELECT count(*), max(id) FROM papers")[:],
    ]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def verdicts(db: Database) -> dict[str, Any]:
    """AI 專家認為每日推薦的新論文值不值得讀，以及補選的成效。"""
    judged, worth = db.one(
        "SELECT count(*), coalesce(sum(f.worth_reading), 0) FROM feedback f "
        "JOIN papers p ON p.id = f.paper_id AND p.backlog = 0 "
        "WHERE f.id IN (SELECT max(id) FROM feedback WHERE rater = 'expert' GROUP BY paper_id) "
        "AND f.worth_reading IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM recommendations r JOIN runs ON runs.id = r.run_id "
        "WHERE r.paper_id = f.paper_id AND runs.status = 'done' "
        "AND json_extract(runs.stats, '$.mode') = 'daily') "
        # 補選的一定是值得讀，算進去會高估。
        "AND f.paper_id NOT IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(expert.rescued(db))),),
    )
    return {
        "judged": judged,
        "worth": worth,
        "rescue": expert.rescue_stats(db),
        "least": round(expert._RESCUE_RATE * 100),
    }


def _proposal(db: Database, row: Any, withdrawn: set[int]) -> dict[str, Any]:
    body = json.loads(row["body"])
    # 最新的舊版在前。目前的題目與內容已經是修訂後的版本。
    revisions = [
        {**dict(old), "body": json.loads(old["body"])}
        for old in db.all(
            "SELECT * FROM proposal_revisions WHERE proposal_id = ? ORDER BY id DESC", (row["id"],)
        )
    ]
    # 重新查核時已經比較過的，會列在最接近的研究，不必再提醒。
    known = {title_key(prior["title"]) for prior in body["prior"]}
    matches = [
        {**dict(match), "paper": paper, "withdrawn": paper.id in withdrawn}
        for match in db.all(
            "SELECT * FROM proposal_matches WHERE proposal_id = ? "
            "AND relation IN ('solves', 'partial') "
            "ORDER BY relation = 'partial', created_at DESC, similarity DESC",
            (row["id"],),
        )
        if (paper := get_paper(db, match["paper_id"])) and title_key(paper.title) not in known
    ]
    return {
        **dict(row),
        "body": body,
        "note": row["user_note"],
        "revisions": revisions,
        "decided_on_old": bool(
            revisions and row["decided_at"] and row["decided_at"] < revisions[0]["replaced_at"]
        ),
        "matches": matches,
    }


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
