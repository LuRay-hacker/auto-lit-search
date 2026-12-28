"""首頁的閱讀順序與閱讀清單。"""

from __future__ import annotations

from .conftest import TOPICS, seed_demo


def judge(db, paper_id: int, worth: int, rater: str = "expert", reason: str | None = None) -> None:
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading, reason) "
        "VALUES (?, 'weekly', ?, ?, ?)",
        (paper_id, rater, worth, reason),
    )


def order(html: str) -> list[int]:
    """畫面由上到下的論文編號。"""
    return sorted(range(1, 11), key=lambda i: html.index(f'data-paper="{i}"'))


def test_reading_order_and_rejected_papers_last(client, db):
    seed_demo(db)
    for paper_id in (1, 3):
        judge(db, paper_id, 0, reason=f"理由{paper_id}")
    for paper_id in (6, 8):
        judge(db, paper_id, 1)
    html = client.get("/").text
    # 認為值得讀的先，不足三篇時補尚未判斷的；不值得讀的排最後並保留原因。
    assert order(html) == [6, 8, 2, 4, 5, 7, 9, 10, 1, 3]
    assert "先讀這 3 篇" in html and "其餘 5 篇" in html and "AI 專家認為不值得讀 2 篇" in html
    assert "理由1" in html.split("不值得讀 2 篇")[1]
    # 推薦紀錄的順序不變。
    rows = db.all("SELECT paper_id FROM recommendations ORDER BY position")
    assert [row[0] for row in rows] == list(range(1, 11))


def test_own_opinion_and_read_papers_change_the_order(client, db):
    seed_demo(db)
    judge(db, 1, 0)
    judge(db, 1, 1, "user")
    judge(db, 2, 0, "user")
    client.post("/api/papers/3/feedback", json={"context": "weekly", "reading_state": "read"})
    html = client.get("/").text
    assert order(html)[:3] == [1, 4, 5] and "AI 專家認為不值得讀" not in html


def test_details_are_collapsed_but_titles_are_visible(client, db):
    seed_demo(db)
    for part in client.get("/").text.split('<article class="paper"')[1:]:
        summary, details = part.split("</summary>", 1)
        assert "[示範]" in summary and "這是示範文字" in summary and "只依據摘要" in summary
        assert "推薦理由" in details and "推薦理由" not in summary
        # 按鈕不能放在 summary 裡，否則點按鈕會同時展開。
        assert "<button" not in summary.split("<summary>")[1]


def test_marks_expert_comment_written_from_abstract(client, db):
    run_id = seed_demo(db, depth="deep")
    judge(db, 1, 1, reason="專家理由")
    judge(db, 2, 1, reason="專家理由")
    db.execute(
        """UPDATE recommendations SET evidence = '[{"quote": "x", "source": "fulltext"}]' """
        "WHERE paper_id = 1"
    )
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result, "
        "created_at) VALUES (1, 'deep', 'x', 'x', 'x', '{}', '2020-01-01T00:00:00Z')"
    )
    html = client.get(f"/runs/{run_id}").text
    first, second = (html.split(f'data-paper="{i}"')[1].split("</article>")[0] for i in (1, 2))
    assert "依據全文" in first and "寫成時只看摘要" in first
    assert "寫成時只看摘要" not in second


def test_reading_lists_survive_reload(client, db):
    seed_demo(db)
    assert "這份清單還沒有論文" in client.get("/library?list=later").text
    client.post("/api/papers/2/feedback", json={"context": "weekly", "reading_state": "later"})
    client.post("/api/papers/3/feedback", json={"context": "weekly", "reading_state": "read"})
    later, read = (client.get(f"/library?list={name}").text for name in ("later", "read"))
    assert TOPICS[1] in later and TOPICS[2] not in later and 'data-count="later">1<' in later
    assert TOPICS[2] in read and TOPICS[1] not in read
    client.post("/api/papers/2/feedback", json={"context": "weekly", "reading_state": None})
    assert TOPICS[1] not in client.get("/library?list=later").text
