from __future__ import annotations

import json

import pytest

from autolit.core import Paper, PubStatus, upsert_paper

from .conftest import TOPICS, seed_demo


@pytest.fixture
def extra(db):
    """沒有推薦過的論文。"""
    seed_demo(db)
    paper_id, _ = upsert_paper(
        db,
        Paper(
            title="[示範] Sparse Routing (v2): a C++ study",
            abstract="Fabricated abstract about zebra networks.",
            arxiv_id="1111.00001",
            doi="10.1234/demo.5(6)",
            year=2025,
            pub_status=PubStatus.PREPRINT,
        ),
        source="demo",
        external_id="extra",
    )
    return paper_id


def titles(client, query: str) -> int:
    response = client.get(f"/library?{query}")
    assert response.status_code == 200
    return response.text.count('<article class="paper"')


@pytest.mark.parametrize(
    ("query", "count"),
    [
        ("", 11),
        ("q=zebra", 1),
        ("q=ZEBR", 1),
        ("q=C%2B%2B+(v2):+%22study", 1),
        ("q=arXiv:1111.00001", 1),
        ("q=1111.00001v3", 1),
        ("q=https://arxiv.org/abs/1111.00001", 1),
        ("q=https://www.arxiv.org/pdf/1111.00001v2.pdf", 1),
        ("q=http://arxiv.org/html/1111.00001v1%23S1", 1),
        ("q=https://doi.org/10.48550/arXiv.1111.00001", 1),
        ("q=https://arxiv.org/abs/9999.99999", 0),
        ("q=https://doi.org/10.1234/Demo.5(6)", 1),
        ("q=https://dl.acm.org/doi/pdf/10.1234/demo.5(6)?download=true", 1),
        ("q=doi:10.1234/DEMO.5(6)", 1),
        ("q=10.1234/demo", 0),
        ("q=%22+OR+(", 0),
        ("q=%2B%2B", 0),
        ("q=fabricated+zebra", 1),
        ("recommended=yes", 10),
        ("recommended=no", 1),
        ("status=preprint", 5),
        ("venue=%E7%A4%BA%E7%AF%84%E6%9C%83%E8%AD%B0", 3),
        ("until=2025-06-01", 1),
        ("since=2026-01-01", 10),
        ("page=99", 11),
    ],
)
def test_search_and_filters(client, extra, query, count):
    assert titles(client, query) == count


def test_bad_filter_is_rejected(client):
    assert client.get("/library?status=x").status_code == 404
    assert client.get("/library?page=x").status_code == 404


def test_says_why_a_paper_was_not_recommended(client, db, extra):
    def why() -> str:
        return client.get("/library?q=zebra").text

    assert "還沒輪到評估" in why()
    runs = [
        db.execute("INSERT INTO runs (kind, status) VALUES ('recommend', 'done')").lastrowid
        for _ in range(2)
    ]
    for run_id, stage, kept, reason in [
        (runs[0], "select", 0, "舊原因"),
        (runs[1], "prefilter", 1, None),
        (runs[1], "abstract", 0, "摘要排名未進深讀名單"),
        (runs[1], "prefilter_candidate", 0, "版本比較的原因"),
    ]:
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, kept, reason) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, extra, stage, kept, reason),
        )
    html = why()
    assert "日摘要評估：摘要排名未進深讀名單" in html
    # 不能透露版本比較的內容。
    assert "舊原因" not in html and "版本比較" not in html
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) "
        "VALUES (?, 'weekly', 'expert', 0)",
        (extra,),
    )
    assert "AI 專家判斷不值得讀" in why()
    client.post(
        f"/api/papers/{extra}/feedback", json={"context": "weekly", "reading_state": "later"}
    )
    assert "你已加入清單" in why()
    db.execute("UPDATE papers SET abstract = NULL WHERE id = ?", (extra,))
    assert "沒有摘要" in client.get("/library?q=sparse").text


def test_recommended_paper_links_to_its_list(client, extra):
    html = client.get("/library?q=budgeted").text
    assert TOPICS[1] in html and "推薦過" in html and 'href="/runs/1"' in html


def test_pages_keep_the_filters(client, db, monkeypatch):
    from autolit.web import library

    seed_demo(db)
    monkeypatch.setattr(library, "PAGE_SIZE", 4)
    first = client.get("/library?q=fabricated&status=published").text
    assert "第 1 /" not in first
    first = client.get("/library?q=fabricated").text
    assert "第 1 / 3 頁" in first and "/library?q=fabricated&amp;page=2" in first
    assert titles(client, "q=fabricated&page=3") == 2


def test_withdrawn_paper_is_labelled(client, db, extra):
    recommended = db.one("SELECT min(paper_id) FROM recommendations")[0]
    db.execute("UPDATE papers SET pub_status = 'preprint' WHERE id = ?", (recommended,))
    for paper_id in (recommended, extra):
        db.execute(
            "INSERT INTO paper_sources (source, external_id, paper_id, raw) VALUES "
            """('arxiv', ?, ?, '{"comment": "This paper has been withdrawn by arXiv"}')""",
            (f"w{paper_id}", paper_id),
        )
    library = client.get("/library").text
    assert library.count("已撤回</span>") == 2
    assert "作者或 arXiv 已撤回這篇論文</" in library
    assert "論文已撤回</span>" in client.get("/").text


def test_shows_chinese_analysis_of_the_abstract(client, db, extra):
    def page() -> str:
        return client.get("/library?q=zebra").text

    assert "中文分析" not in page()
    client.post(
        f"/api/papers/{extra}/feedback", json={"context": "weekly", "reading_state": "later"}
    )
    assert "還沒有中文分析" in page()
    for version, reason in [("1", "舊的一行"), ("2", "白話\n做法\n延伸")]:
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'abstract', 'x', 'x', ?, ?)",
            (extra, version, json.dumps({"reason_zh": reason})),
        )
        html = page()
        assert "還沒有中文分析" not in html and "只看摘要" in html
        assert ("舊的一行" in html) is (version == "1")
    summary, details = html.split("</summary>", 1)
    assert "白話" in summary and "做法" in details and "延伸" in details.split("系統推測")[1]


def test_analysis_prefers_the_primary_model(client, db, settings, extra):
    def add(provider: str, version: str, reason: str) -> str:
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
            "VALUES (?, 'abstract', ?, 'x', ?, ?)",
            (extra, provider, version, json.dumps({"reason_zh": reason})),
        )
        return client.get("/library?q=zebra").text

    primary = settings.llm.primary
    assert "複查模型一" in add("other", "1", "複查模型一")
    assert "主模型一" in add(primary, "1", "主模型一")
    html = add("other", "2", "複查模型二")
    assert "主模型一" in html and "複查模型" not in html
    assert "主模型二" in add(primary, "2", "主模型二")
