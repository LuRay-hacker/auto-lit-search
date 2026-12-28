from __future__ import annotations

import json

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


def test_evaluation_table_and_errors(client, db, monkeypatch):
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

    # 有新資料才重算，否則沿用上次的結果。
    seed_demo(db)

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


def recheck(result: str, note: str | None = None) -> dict:
    return {"date": "2026-12-28", "result": result, "note": note, "compared": []}


def test_revised_proposal_shows_new_version_and_keeps_old(client, db):
    proposal_id = seed_proposal(db, gap="新缺口", recheck=recheck("revised"))
    plain_id = seed_proposal(db)
    old = json.loads(db.one("SELECT body FROM proposals WHERE id = ?", (plain_id,))[0])
    db.execute(
        "INSERT INTO proposal_revisions (proposal_id, title, body, replaced_at) "
        "VALUES (?, '舊題目', ?, '2026-12-28T02:00:00Z')",
        (proposal_id, json.dumps({**old, "gap": "舊缺口"})),
    )
    db.execute(
        "UPDATE proposals SET status = 'adopted', decided_at = '2026-12-28T01:00:00Z' WHERE id = ?",
        (proposal_id,),
    )
    plain, revised = client.get("/proposals").text.split("<article")[1:]
    assert "重新查核並改寫" in revised and "看舊版時做的" in revised
    assert revised.index("新缺口") < revised.index("舊版：舊題目") < revised.index("舊缺口")
    assert "重新查核" not in plain and "舊版：" not in plain
    # 看過新版後重新決定，就不必再提醒。
    db.execute("UPDATE proposals SET decided_at = '2026-12-28T03:00:00Z' WHERE status = 'adopted'")
    assert "看舊版時做的" not in client.get("/proposals").text


def test_unsound_proposal_is_highlighted(client, db):
    seed_proposal(db, recheck=recheck("unsound", "假設由定義就能推出"))
    html = client.get("/proposals").text
    notice = html.split('<div class="notice">')[1].split("</div>")[0]
    assert "認為這個方向不成立" in notice and "假設由定義就能推出" in notice
    assert "重新查核並改寫" not in html


def test_new_overlapping_research(client, db):
    seed_demo(db)
    proposal_id = seed_proposal(db)
    assert "可能相關的新研究" not in client.get("/proposals").text
    relations = {4: "partial", 5: "solves", 6: "related", 7: "unrelated", 8: "partial"}
    for paper_id, relation in relations.items():
        db.execute(
            "INSERT INTO proposal_matches (proposal_id, paper_id, relation, why_zh, quote, "
            "similarity, model) VALUES (?, ?, ?, ?, ?, 0.5, 'x')",
            (proposal_id, paper_id, relation, f"<b>原因{paper_id}</b>", f"quote-{paper_id}"),
        )
    # 重新查核時比較過的，已列在最接近的研究。
    title = db.one("SELECT title FROM papers WHERE id = 8")[0]
    prior = json.dumps([{"title": title, "url": None, "difference": "已比較"}])
    db.execute("UPDATE proposals SET body = json_set(body, '$.prior', json(?))", (prior,))
    html = client.get("/proposals").text
    assert "可能相關的新研究（2 篇）" in html and "判斷只看摘要" in html
    assert html.index("可能已經解決這個問題") < html.index("原因5") < html.index("可能有部分重疊")
    assert "quote-4" in html and "&lt;b&gt;原因4" in html
    assert not any(f"原因{i}" in html for i in (6, 7, 8))


def test_evaluation_is_only_computed_again_when_data_changes(client, db, monkeypatch):
    seed_demo(db)
    calls = []
    empty = {
        "methods": {},
        "labels": 0,
        "worth_reading": 0,
        "raters": {},
        "sufficient": False,
        "message": "少",
    }
    monkeypatch.setattr(iterate, "evaluate", lambda db, settings: calls.append(1) or empty)

    def computed() -> int:
        calls.clear()
        assert "少" in client.get("/quality/evaluation").text
        return len(calls)

    assert [computed(), computed()] == [1, 0]
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) "
        "VALUES (1, 'weekly', 'expert', 1)"
    )
    assert [computed(), computed()] == [1, 0]
    # 沒有判斷過的論文有了評估，不影響回測。
    result = '{"relevance": 9, "novelty": 9, "extension": 9}'
    insert = (
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'abstract', 'codex', 'x', 'x', ?)"
    )
    db.execute(insert, (2, result))
    assert computed() == 0
    db.execute(insert, (1, result))
    assert [computed(), computed()] == [1, 0]
    db.execute("UPDATE papers SET abstract = '改過的摘要' WHERE id = 1")
    assert [computed(), computed()] == [1, 0]
