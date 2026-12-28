from __future__ import annotations

import json

import pytest

from autolit.web import create_app

from .conftest import seed_demo


def mark(client, paper_id, **change):
    return client.post(
        f"/api/papers/{paper_id}/feedback", json={"context": "weekly", "run_id": 1, **change}
    )


def test_empty_pages(client):
    assert "還沒有推薦清單" in client.get("/").text
    assert "產生標記清單" in client.get("/calibration").text
    assert "還沒有判斷紀錄" in client.get("/history").text


def test_shows_ten_with_reason_and_status(client, db):
    seed_demo(db)
    html = client.get("/").text
    assert html.count('<article class="paper"') == 10
    assert html.count("這是示範文字") == 20  # 標題列一句，展開後完整理由
    for text in ("已正式發表", "作者自稱已錄取", "僅預印本", "依摘要推薦", "依據不足", "刻意探索"):
        assert text in html


def test_mark_persists_and_can_be_changed(client, db):
    seed_demo(db)
    assert mark(client, 1, worth_reading=True).json()["worth_reading"] == 1
    assert client.get("/").text.count('aria-pressed="true"') == 1
    mark(client, 1, worth_reading=False)
    assert mark(client, 1, worth_reading=None).json()["worth_reading"] is None
    assert db.one("SELECT count(*) FROM feedback")[0] == 3


def test_each_row_keeps_full_state_and_repeats_are_ignored(client, db):
    seed_demo(db)
    mark(client, 1, worth_reading=True)
    mark(client, 1, note=" 想看實驗 ")
    mark(client, 1, note="想看實驗")
    rows = db.all("SELECT * FROM feedback")
    assert len(rows) == 2
    assert (rows[1]["worth_reading"], rows[1]["note"], rows[1]["run_id"]) == (1, "想看實驗", 1)


def test_rejects_bad_input(client, db):
    seed_demo(db)
    assert mark(client, 999, worth_reading=True).status_code == 404
    assert mark(client, 1, novelty=3).status_code == 422
    assert mark(client, 1, run_id=99, worth_reading=True).status_code == 404
    assert client.get("/runs/99").status_code == 404
    assert db.one("SELECT count(*) FROM feedback")[0] == 0


def test_blocks_other_sites(client, db):
    seed_demo(db)
    url, body = "/api/papers/1/feedback", '{"context": "weekly", "worth_reading": true}'
    json_type = {"content-type": "application/json"}
    evil = {**json_type, "origin": "https://evil.example"}
    assert client.post(url, content=body, headers=evil).status_code == 403
    assert client.post(url, content=body, headers={"content-type": "text/plain"}).status_code == 415
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    same = {**json_type, "origin": "http://127.0.0.1:8765"}
    assert client.post(url, content=body, headers=same).status_code == 200


def test_only_loopback(settings):
    settings.web.host = "0.0.0.0"
    with pytest.raises(ValueError, match="本機"):
        create_app(settings)


def test_paper_text_is_escaped(client, db):
    seed_demo(db)
    db.execute("UPDATE papers SET title = '<script>alert(1)</script>' WHERE id = 1")
    db.execute("UPDATE recommendations SET reason_zh = '<img src=x>' WHERE paper_id = 1")
    html = client.get("/").text
    assert "<script>alert" not in html and "<img src=x>" not in html


def test_unverifiable_quote_is_flagged(client, db):
    seed_demo(db)
    assert "無法核對" not in client.get("/").text
    db.execute("UPDATE papers SET abstract = 'Something else entirely.' WHERE id = 1")
    assert client.get("/").text.count("無法核對") == 1


def test_unfinished_run_keeps_previous_list(client, db):
    seed_demo(db)
    db.execute("INSERT INTO runs (kind, status, error) VALUES ('recommend', 'failed', '額度用完')")
    html = client.get("/").text
    assert "額度用完" in html and "較早完成的清單" in html
    assert html.count('<article class="paper"') == 10


def test_calibration_hides_system_opinion_and_advances(client, db):
    seed_demo(db)
    html = client.get("/calibration").text
    assert "第 1 篇" in html and "Verifying Retrieval" in html
    for hidden in ("這是示範文字", "符合偏好", "high", "推薦理由"):
        assert hidden not in html
    client.post("/api/papers/1/feedback", json={"context": "calibration", "worth_reading": False})
    assert "Budgeted Agentic Search" in client.get("/calibration").text
    assert client.get("/calibration?n=11").status_code == 404
    db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading) "
        "SELECT paper_id, 'calibration', 1 FROM calibration_items"
    )
    assert "10 篇都標記完了" in client.get("/calibration").text


def test_history_groups(client, db):
    seed_demo(db)
    mark(client, 1, worth_reading=True, note="重點")
    mark(client, 2, worth_reading=False)
    html = client.get("/history").text
    assert "你認為不值得讀（1）" in html and "重點" in html


def test_calibration_explains_when_there_are_too_few_papers(client):
    response = client.post("/api/calibration", json={})
    assert response.status_code == 503 and "請先抓取更多論文" in response.json()["detail"]


def test_preference_label_needs_a_trained_preference(client, db):
    seed_demo(db)
    db.execute("UPDATE runs SET ranker_version_id = 1")
    html = client.get("/").text
    assert html.count("依評分推薦") == 8 and "符合偏好" not in html
    db.execute("""UPDATE ranker_versions SET params = '{"preference": {"coef": [1.0]}}'""")
    html = client.get("/").text
    assert html.count("符合偏好") == 8 and html.count("刻意探索") == 2


def test_expert_and_user_labels_are_kept_apart(client, db):
    seed_demo(db)
    url = "/api/papers/1/feedback"
    body = {"context": "calibration", "worth_reading": True}
    client.post(url, json={**body, "rater": "expert", "note": "專家理由"})

    expert_page = client.get("/calibration?rater=expert").text
    assert "AI 專家判斷" in expert_page and "Budgeted Agentic Search" in expert_page
    assert 'data-rater="expert"' in expert_page and "rater=expert&amp;n=3" in expert_page

    # 一般網址仍從第 1 篇開始，並說明 AI 專家已判斷。
    page = client.get("/calibration").text
    assert "Verifying Retrieval" in page and "AI 專家已判斷 1 篇" in page
    assert 'data-rater="user"' in page and "rater=expert" not in page
    assert client.get("/").text.count('aria-pressed="true"') == 0
    assert "AI 專家認為值得讀（1）" in client.get("/history").text
    assert "TY  - " not in client.get("/worth-reading.ris").text
    assert "TY  - " in client.get("/worth-reading.ris?rater=expert").text

    # 一般頁面以文字說明專家的判斷，按鈕不預先選取。
    home = client.get("/").text
    assert (
        'AI 專家：<span class="yes">值得讀' in home
        and "（評語只看摘要）" not in home
        and "專家理由" in home
    )
    assert "專家理由" in page and home.count(">AI 專家尚未判斷</span>") == 9
    assert client.get("/calibration?rater=robot").status_code == 422

    # 使用者的結論和專家相同，也要留下自己的紀錄。
    assert client.post(url, json=body).json()["note"] is None
    rows = db.all("SELECT rater, worth_reading FROM feedback ORDER BY id")
    assert [tuple(r) for r in rows] == [("expert", 1), ("user", 1)]
    assert "你認為值得讀（1）" in client.get("/history").text
    # 專家之後改變看法，不影響使用者的判斷。
    client.post(url, json={**body, "rater": "expert", "worth_reading": False, "reason": "短理由"})
    latest = db.one("SELECT rater, worth_reading FROM latest_feedback WHERE paper_id = 1")
    assert tuple(latest) == ("user", 1)
    assert "短理由" in client.get("/calibration?rater=expert&n=1").text
    # 首頁同時保留使用者的意見和 AI 專家最新的判斷。
    home = client.get("/").text
    assert 'AI 專家：<span class="no">不值得讀' in home and "短理由" in home
    assert home.count('aria-pressed="true"') == 1
    assert client.post(url, json={**body, "rater": "robot"}).status_code == 422


def test_expert_only_preference_is_not_called_yours(client, db):
    seed_demo(db)
    db.execute("UPDATE runs SET ranker_version_id = 1")
    db.execute(
        """UPDATE ranker_versions SET params = '{"preference": {"raters": {"expert": 50}}}'"""
    )
    html = client.get("/").text
    assert html.count("符合 AI 專家判斷") == 8 and "符合偏好" not in html


def test_deep_list_says_which_papers_were_read_in_full(client, db):
    seed_demo(db, depth="deep")
    db.execute(
        """UPDATE recommendations SET evidence = '[{"quote": "some words from the full text", """
        """"source": "fulltext"}]' WHERE position = 1"""
    )
    notes = {
        "closest": [
            {"paper_id": 2, "difference_zh": "差在評估方式"},
            {"paper_id": 99, "difference_zh": "x"},
        ],
        "limitation_zh": "只測英文",
        "next_step_zh": "加入中文資料",
    }
    for paper_id in (1, 3):
        db.execute(
            "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result, "
            "created_at) VALUES (?, 'deep', 'fake', 'm', 'v', ?, '2026-01-01T00:00:00Z')",
            (paper_id, json.dumps(notes)),
        )
    html = client.get("/").text
    assert "1 篇讀過全文，9 篇找不到免費全文" in html
    assert html.count("只依據摘要") == 9 and html.count("只測英文") == 1
    assert "差在評估方式" in html and "加入中文資料" in html


def test_pages_do_not_ask_the_user_to_mark(client, db):
    pages = [client.get(url).text for url in ("/", "/proposals", "/history", "/quality")]
    seed_demo(db)
    pages += [client.get(url).text for url in ("/", "/history")]
    for html in pages:
        assert "校準標記" not in html and "先標記" not in html and "已標記" not in html
    # 自己的意見預設收合；校準頁仍可從網址開啟。
    assert pages[4].count('<details class="opinion"><summary>我的意見（選填）') == 10
    assert client.get("/calibration").status_code == 200


def test_import_page_and_late_reading(client, db, settings):
    run_id = seed_demo(db, depth="deep")
    db.execute("UPDATE papers SET arxiv_id = NULL, pdf_url = NULL WHERE id IN (1, 2)")
    html = client.get(f"/runs/{run_id}").text
    assert html.count("系統還沒有這篇的全文") == 2
    folder = settings.data_dir / "pdf"
    html = client.get("/pdfs").text
    assert "缺全文的推薦論文（2）" in html and "https://example.org/1" in html
    (folder / "bad.pdf").write_bytes(b"x")
    assert "檔案無法開啟" in client.get("/pdfs").text
    result = {
        "reason_zh": "白話說明\n全文作法\n延伸推測",
        "evidence": [{"quote": "a quote from the body", "source": "fulltext"}],
        "limitation_zh": "全文指出的限制",
        "next_step_zh": "下一步",
        "closest": [],
    }
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (1, 'deep', 'fake', 'fake', 'v', ?)",
        (json.dumps(result),),
    )
    html = client.get(f"/runs/{run_id}").text
    assert "之後才補讀全文" in html and "全文作法" in html and "全文指出的限制" in html
    assert html.count("系統還沒有這篇的全文") == 1
    assert "缺全文的推薦論文（1）" in client.get("/pdfs").text
