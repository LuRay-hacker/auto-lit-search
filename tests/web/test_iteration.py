from __future__ import annotations

from autolit import iterate
from autolit.ranking.errors import RankingError

from .conftest import seed_demo, seed_proposal


def test_proposal_shows_basis_and_scope(client, db):
    assert "還沒有研究提案" in client.get("/proposals").text
    seed_proposal(db)
    html = client.get("/proposals").text
    for text in (
        "在本次檢索範圍內未找到直接解法",
        "論文還太少",
        "論文依據（3 篇）",
        "conflicting evidence RAG",
    ):
        assert text in html
    seed_proposal(db, basis="expert")
    assert "依 AI 專家判斷值得讀的論文整理" in client.get("/proposals").text
    seed_proposal(db, prior=[{"title": "x", "url": "javascript:alert(1)", "difference": "y"}])
    assert "javascript:" not in client.get("/proposals").text


def test_proposal_marks_support_level_and_reading(client, db):
    def support(**extra):
        return {"paper_id": 1, "title": "[示範] 論文", "quote": "q", "why": "w", **extra}

    prior = {"title": "[示範] 既有研究", "url": None, "difference": "d"}
    labels = ("直接支持", "間接支持", "讀過全文摘錄", "只看摘要", "範圍較小")
    # 舊提案沒有這些欄位，不能猜。
    seed_proposal(db)
    html = client.get("/proposals").text
    assert not any(text in html for text in labels)

    db.execute("DELETE FROM proposals")
    seed_proposal(
        db,
        support=[
            support(level="direct", fulltext=True),
            support(level="indirect", fulltext=False),
            support(level="indirect", fulltext=True),
        ],
        prior=[{**prior, "fulltext": False}],
        search={
            "date": "2026-12-28",
            "queries": ["q"],
            "found": 1,
            "scope": "只有本機資料庫（arXiv 查詢失敗，範圍較小）",
        },
    )
    html = client.get("/proposals").text
    assert [html.count(text) for text in labels[:4]] == [1, 2, 2, 2]
    assert "可能漏掉已經解決這個問題的研究" in html


def test_decision_and_reason_are_saved_separately(client, db):
    pid = seed_proposal(db)
    url = f"/api/proposals/{pid}"
    assert client.post(url, json={"status": "adopted"}).json()["status"] == "adopted"
    assert client.post(url, json={"note": "可以做"}).json() == {
        "status": "adopted",
        "note": "可以做",
    }
    assert db.one("SELECT decided_at FROM proposals")[0]
    assert client.post(url, json={"status": None}).json()["status"] == "pending"
    row = db.one("SELECT * FROM proposals")
    assert row["decided_at"] is None and row["user_note"] == "可以做"
    assert client.post(url, json={"status": "great"}).status_code == 422
    assert client.post("/api/proposals/99", json={"status": "kept"}).status_code == 404


def test_evaluation_without_enough_labels_shows_no_numbers(client, db):
    html = client.get("/quality/evaluation").text
    assert "證據不足" in html and "AUC" not in html


def test_evaluation_table_and_errors(client, monkeypatch):
    report = {
        "labels": 20,
        "worth_reading": 10,
        "raters": {"expert": 20},
        "sufficient": True,
        "compared_on": 20,
        "message": "信賴區間重疊的方法，不能說誰比較好。",
        "methods": {"bm25": None, "current": {"auc": 0.7, "low": 0.5, "high": 0.9, "n": 20}},
    }
    monkeypatch.setattr(iterate, "evaluate", lambda db, settings: report)
    html = client.get("/quality/evaluation").text
    assert "AI 專家判斷 20 篇" in html and "不能只解讀為你的偏好" in html
    assert html.index("目前版本") < html.index("只比對關鍵字") and "資料不足" in html

    def fail(db, settings):
        raise RankingError("Ollama 沒有開啟")

    monkeypatch.setattr(iterate, "evaluate", fail)
    assert "Ollama 沒有開啟" in client.get("/quality/evaluation").text


def test_running_comparison_hides_wins_and_old_version_can_be_restored(client, db):
    db.execute(
        "INSERT INTO ranker_versions (parent_id, note, status) VALUES (1, '新', 'candidate')"
    )
    html = client.get("/quality").text
    assert "0 / 60" in html and "勝" not in html and "改用這一版" not in html
    iterate.activate(db, 2)
    assert "改用這一版" in client.get("/quality").text
    assert client.post("/api/ranker-versions/1/activate", json={}).json() == {"active": 1}
    assert db.one("SELECT id FROM ranker_versions WHERE status = 'active'")[0] == 1
    assert client.post("/api/ranker-versions/9/activate", json={}).status_code == 404


def test_marking_pages_do_not_reveal_ranker_version(client, db):
    seed_demo(db)
    db.execute(
        "INSERT INTO ranker_versions (id, note, status) VALUES (777, '機密版本', 'candidate')"
    )
    before = client.get("/").text, client.get("/calibration").text
    db.execute("UPDATE recommendations SET ranker_version_id = 777 WHERE position < 5")
    assert (client.get("/").text, client.get("/calibration").text) == before
    assert "機密版本" not in before[0] + before[1]
