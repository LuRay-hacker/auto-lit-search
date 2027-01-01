"""經典論文：加入、重跑與移除。論文都是虛構的。"""

from __future__ import annotations

import json
from datetime import date

from autolit.core import Paper, PubStatus, classic_papers, excluded_papers, upsert_paper
from autolit.iterate import audit
from autolit.ranking import backlog, prefilter
from autolit.sources import classics


def _list(count: int = 3) -> list[classics.Classic]:
    return [
        classics.Classic(
            key=f"1706.0000{i}",
            topic="語言模型" if i < 3 else "檢索",
            why_zh=f"說明 {i}",
            cited_here=i,
            paper=Paper(
                title=f"Demo classic number {i}",
                abstract="Retrieval-augmented text made up for a test.",
                authors=["Demo Author"],
                arxiv_id=f"1706.0000{i}",
                venue="NeurIPS 2017",
                year=2017,
                pub_status=PubStatus.PUBLISHED,
            ),
        )
        for i in range(1, count + 1)
    ]


def test_classics_never_cost_quota_or_get_recommended(db, settings):
    other, _ = upsert_paper(
        db,
        Paper(title="Plain old paper", abstract="Text.", published_at=date(2025, 3, 2)),
        source="demo",
        external_id="1",
    )
    assert classics.add(db, _list()) == {"inserted": 3, "updated": 0, "unchanged": 0}
    found = classic_papers(db)
    assert len(found) == 3 and found <= excluded_papers(db)
    # 一般舊論文不受影響。
    assert backlog.waiting(db, settings.llm.primary) == [other]
    assert prefilter.candidate_pool(db, settings) == [other]
    assert audit.unread(db) == [other]
    assert [i for ids in audit.pending(db).values() for i in ids] == [other]


def test_rerun_updates_text_without_duplicates(db):
    classics.add(db, _list())
    changed = _list()
    changed[0].why_zh = "新的說明"
    assert classics.add(db, changed)["inserted"] == 0
    assert classics.by_topic(db) == {"語言模型": 2, "檢索": 1}
    raw = json.loads(
        db.one("SELECT raw FROM paper_sources WHERE external_id = '1706.00001'")["raw"]
    )
    assert raw["why_zh"] == "新的說明" and raw["added"] is True


def test_remove_keeps_papers_that_belong_elsewhere(db):
    known = _list()[0].paper
    first, _ = upsert_paper(db, known, source="arxiv", external_id="1706.00001")
    classics.add(db, _list())
    marked = db.one("SELECT paper_id FROM paper_sources WHERE external_id = '1706.00002'")[0]
    db.execute(
        "INSERT INTO feedback (paper_id, context, reading_state) VALUES (?, 'weekly', 'later')",
        (marked,),
    )
    assert classics.remove(db) == {"deleted": 1, "untagged": 1, "kept": 1}
    assert [row["id"] for row in db.all("SELECT id FROM papers ORDER BY id")] == [first, marked]
    assert classic_papers(db) == {marked}


def test_list_file_round_trip(settings):
    path = classics.list_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([c.model_dump(mode="json") for c in _list()], ensure_ascii=False),
        encoding="utf-8",
    )
    assert classics.load(path) == _list()
