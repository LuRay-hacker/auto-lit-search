"""假資料。論文都是虛構的，標題以「示範」開頭，避免誤認為真實推薦。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from autolit.core import Database, Paper, PubStatus, upsert_paper
from autolit.web import create_app

TOPICS = [
    "Verifying Retrieval Before Generation",
    "Budgeted Agentic Search",
    "Reranking with Counterfactual Passages",
    "Memory Consolidation for Long-Running Agents",
    "When Long Context Beats Retrieval",
    "Graph Paths as Evidence",
    "Query Rewriting under Uncertainty",
    "Evaluating Citations in Generated Answers",
    "Index Updates without Re-embedding",
    "Conflicting Sources in Multi-Document Answers",
]


def seed_demo(db: Database, *, depth: str = "abstract") -> int:
    """寫入一份 10 篇的推薦清單，並把同一批論文放進標記清單。"""
    run_id = db.execute(
        "INSERT INTO runs (kind, depth, status, finished_at) "
        "VALUES ('recommend', ?, 'done', '2026-12-28T01:00:00Z')",
        (depth,),
    ).lastrowid
    for i, topic in enumerate(TOPICS, 1):
        status = (PubStatus.PUBLISHED, PubStatus.PREPRINT, PubStatus.CLAIMED)[i % 3]
        quote = "The method fails when retrieved passages contradict each other"
        paper_id, _ = upsert_paper(
            db,
            Paper(
                title=f"[示範] {topic}",
                abstract=f"This is fabricated text used to preview the page. {quote}, "
                "which leaves open how a system should weigh the sources.",
                authors=["Demo Author", "Sample Writer"],
                arxiv_id=f"0000.{i:05d}",
                venue="示範會議" if status is PubStatus.PUBLISHED else None,
                year=2026,
                pub_status=status,
                landing_url=f"https://example.org/{i}",
                pdf_url=f"https://example.org/{i}.pdf",
                citations=i,
            ),
            source="demo",
            external_id=str(i),
        )
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh, evidence) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                run_id,
                paper_id,
                i,
                "explore" if i > 8 else "ranked",
                "這是示範文字：論文明確指出來源互相矛盾時方法會失效，可以延伸研究如何衡量各來源的可信度。",
                json.dumps([{"quote": quote, "source": "abstract"}] if i != 5 else []),
            ),
        )
        db.execute(
            "INSERT INTO calibration_items (paper_id, position, stratum) VALUES (?, ?, 'high')",
            (paper_id, i),
        )
    return run_id


@pytest.fixture
def client(settings, db):
    return TestClient(create_app(settings), base_url="http://127.0.0.1:8765")
