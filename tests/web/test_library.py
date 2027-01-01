from __future__ import annotations

import json
import re
from datetime import date

import pytest

from autolit.core import Paper, PubStatus, upsert_paper

from .conftest import TOPICS, make_old, seed_demo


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
        # 只知道年份的論文，整年都在範圍內才列出。
        ("until=2025-06-01", 0),
        ("until=2025-06-01&loose=1", 1),
        ("until=2025-12-31", 1),
        ("since=2025-01-01&until=2025-12-31", 1),
        ("since=2026-01-01", 10),
        ("page=99", 11),
    ],
)
def test_search_and_filters(client, extra, query, count):
    assert titles(client, query) == count


def test_bad_filter_is_rejected(client):
    assert client.get("/library?status=x").status_code == 404
    assert client.get("/library?page=x").status_code == 404


def test_says_why_a_paper_was_not_recommended(client, db, settings, extra):
    def why() -> str:
        return client.get("/library?q=zebra").text

    assert "排隊等待評估" in why() and "沒有推薦</span>" not in why()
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
    # 沒有評估結果的都是排隊中，不論上次停在哪一步。
    assert "排隊等待評估" in why() and "沒有推薦</span>" not in why()
    evaluate(db, settings, extra, relevance=9, novelty=5)
    html = why()
    assert "日摘要評估：依摘要評分後排名較後面" in html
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
    assert "AI 專家判斷不值得讀" in why()
    db.execute("DELETE FROM feedback WHERE rater = 'expert'")
    assert "你已加入清單" in why()
    db.execute("UPDATE papers SET abstract = NULL WHERE id = ?", (extra,))
    assert "沒有摘要" in client.get("/library?q=sparse").text


def test_waiting_papers_are_not_called_rejected(client, db, settings, extra):
    settings.backlog.min_quality = 18

    def why() -> str:
        html = client.get("/library?q=zebra").text
        return re.search(r'<span class="tag">(.*?)</p>', html)[1]

    def prefilter(reason: str, started: str) -> None:
        run_id = db.execute(
            "INSERT INTO runs (kind, status, started_at) VALUES ('recommend', 'done', ?)",
            (started,),
        ).lastrowid
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, kept, reason) "
            "VALUES (?, ?, 'prefilter', 0, ?)",
            (run_id, extra, reason),
        )

    prefilter("今天的名額先給新論文", "2026-01-01T00:00:00Z")
    assert why().startswith("排隊等待評估")
    # 排隊之後才評估，舊原因不再適用。
    evaluate(db, settings, extra, relevance=9, novelty=8)
    assert why().startswith("等待下次挑選")
    prefilter("與近 8 週推薦過度相似", "2099-01-01T00:00:00Z")
    assert why().startswith("沒有推薦") and "幾乎相同" in why()

    # 舊論文只說有沒有列入精選。
    make_old(db, extra)
    assert "沒有列入精選" in why() and "16 分，未達精選門檻 18" in why()
    db.execute("DELETE FROM evaluations")
    evaluate(db, settings, extra, relevance=3, novelty=10)
    assert "主題相關度 3" in why()
    db.execute("DELETE FROM evaluations")
    evaluate(db, settings, extra, relevance=9, novelty=10)
    assert why().startswith("等待 AI 專家確認")
    expert(db, extra, 1)
    assert why().startswith("已列入精選") and shown(client, "list=picks") == [extra]
    db.execute("DELETE FROM evaluations")
    db.execute("DELETE FROM feedback")
    assert why().startswith("排隊等待評估")
    db.execute(
        "INSERT INTO evaluation_failures (paper_id, tries, last_on) VALUES (?, 3, '')", (extra,)
    )
    assert why().startswith("無法評估")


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


def test_paper_found_by_coverage_check_is_labelled(client, db, extra):
    recommended = db.one("SELECT min(paper_id) FROM recommendations")[0]
    assert "漏抓檢查補上" not in client.get("/").text + client.get("/library").text
    for paper_id in (recommended, extra):
        db.execute("INSERT INTO coverage_papers (paper_id, score) VALUES (?, 1)", (paper_id,))
    assert "漏抓檢查補上</span>" in client.get("/").text
    assert client.get("/library").text.count("漏抓檢查補上</span>") == 2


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
    summary, details = html.split("<article")[1].split("</summary>", 1)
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


def evaluate(db, settings, paper_id: int, relevance: int, novelty: int, **changes) -> None:
    result = {
        "relevance": relevance,
        "novelty": novelty,
        "extension": 8,
        "reason_zh": "白話\n做法\n延伸",
        "grounded": True,
        **changes,
    }
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'abstract', ?, 'x', 'x', ?)",
        (paper_id, settings.llm.primary, json.dumps(result)),
    )


def shown(client, query: str) -> list[int]:
    html = client.get(f"/library?{query}").text
    return [int(i) for i in re.findall(r'<article class="paper" data-paper="(\d+)"', html)]


def expert(db, paper_id: int, worth: int, rater: str = "expert") -> None:
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) VALUES (?, 'weekly', ?, ?)",
        (paper_id, rater, worth),
    )


def test_old_and_new_papers_are_separate(client, db, settings):
    seed_demo(db)
    for paper_id in range(1, 8):
        make_old(db, paper_id)
    for paper_id in (1, 2, 8):
        evaluate(db, settings, paper_id, relevance=9, novelty=10)
        expert(db, paper_id, 1)
    assert sorted(shown(client, "list=old")) == list(range(1, 8))
    assert sorted(shown(client, "list=new")) == [8, 9, 10]
    assert sorted(shown(client, "list=picks")) == [1, 2]
    html = client.get("/library?list=picks").text
    assert "已評估 2 / 7 篇" in html and "還剩 5 篇" in html
    assert "下次自動執行後才能估算" in html
    # 一直評估失敗的不再等，進度才會有完成的一天。
    db.execute("INSERT INTO evaluation_failures (paper_id, tries, last_on) VALUES (3, 3, '')")
    html = client.get("/library?list=old").text
    assert "已評估 2 / 6 篇" in html and "另有 1 篇" in html
    db.execute(
        "INSERT INTO runs (kind, status, started_at, stats) VALUES ('daily', 'done', "
        """'2026-12-29T01:00:00Z', '{"status": {"backlog": {"remaining": 1, "finish_on": "2027-01-01"}}}')"""
    )
    assert "預計 2027 年 1 月 1 日左右完成" in client.get("/library?list=old").text


def test_picks_need_a_high_score_and_the_expert(client, db, settings):
    settings.backlog.min_quality = 18
    seed_demo(db)
    for paper_id in range(1, 10):
        make_old(db, paper_id, f"2026-0{paper_id}-01")
    scores = {1: (10, 8), 2: (9, 9), 3: (10, 9), 4: (9, 9), 5: (9, 9), 6: (9, 8), 7: (9, 9)}
    for paper_id, (novelty, extension) in scores.items():
        topic = "memory" if paper_id == 2 else "retrieval"
        evaluate(db, settings, paper_id, 9, novelty, extension=extension, topic=topic)
    for paper_id, worth in {1: 1, 2: 1, 3: 1, 4: 0, 6: 1, 7: 1}.items():
        expert(db, paper_id, worth)
    client.post("/api/papers/7/feedback", json={"context": "weekly", "reading_state": "read"})
    # 先分層級，再依主題；不值得讀、未達門檻和已讀的不列入。
    assert shown(client, "list=picks") == [3, 2, 1]
    assert shown(client, "list=picks&sort=old") == [2, 3, 1]
    assert shown(client, "list=picks&sort=rank") == [3, 2, 1]
    html = client.get("/library?list=picks").text
    assert "優先看（2 篇）" in html and "值得看（1 篇）" in html
    assert html.index("優先看（") < html.index(">檢索</h3>") < html.index(">記憶</h3>")
    assert "差 1 分不代表優劣" in html and 'value="rank"' not in html
    # 專家還沒判斷的另外列出，判斷後才移到精選。
    assert shown(client, "list=pending") == [5]
    assert "還不算精選" in client.get("/library?list=pending").text
    expert(db, 5, 1)
    assert shown(client, "list=pending") == [] and 5 in shown(client, "list=picks")
    # 使用者自己的判斷優先；未達門檻的仍在所有舊論文。
    expert(db, 4, 1, "user")
    assert 4 in shown(client, "list=picks")
    assert 6 in shown(client, "list=old") and 'value="rank"' in client.get("/library?list=old").text


def test_picks_show_at_most_a_hundred_first(client, db, settings, monkeypatch):
    from autolit.web import library

    seed_demo(db)
    monkeypatch.setattr(library, "PICKS_SIZE", 2)
    for paper_id in (1, 2, 3):
        make_old(db, paper_id)
        evaluate(db, settings, paper_id, 9, 9, extension=9 if paper_id == 1 else 10)
        expert(db, paper_id, 1)
    assert len(shown(client, "list=picks")) == 2 and len(shown(client, "list=picks&page=2")) == 1
    assert "優先看（3 篇）" in client.get("/library?list=picks&page=2").text


def test_topic_names_match_the_evaluation():
    from autolit.ranking import abstract_eval
    from autolit.web import library

    assert set(library.TOPICS) == set(abstract_eval.TOPICS)


def test_sorting(client, db, settings):
    seed_demo(db)
    days = {1: "2026-03-01", 2: "2026-05-01", 3: "2025-06-01"}
    for paper_id, day in days.items():
        make_old(db, paper_id, day)
    db.execute("UPDATE papers SET published_at = NULL, year = 2025 WHERE id = 4")
    db.execute("DELETE FROM recommendations")
    db.execute("DELETE FROM calibration_items")
    db.execute("DELETE FROM papers WHERE id > 4")
    evaluate(db, settings, 1, relevance=9, novelty=7)
    evaluate(db, settings, 3, relevance=6, novelty=9)
    assert shown(client, "sort=new") == [2, 1, 3, 4] == shown(client, "")
    assert shown(client, "sort=old") == [3, 4, 1, 2]
    # 還沒評估的一律在後面，並且標明。
    assert shown(client, "sort=rank") == [3, 1, 2, 4]
    assert shown(client, "sort=match") == [1, 3, 2, 4]
    html = client.get("/library?sort=match").text
    assert "和研究主題的相關程度" in html and html.count("尚未評估") == 2
    # 有搜尋詞時改依搜尋詞。
    db.execute("UPDATE papers SET abstract = 'fabricated ' || title WHERE id = 1")
    found = client.get("/library?q=retrieval").text
    assert "和搜尋詞的相符程度" in found and "自動：相關性" in found
    assert "依發表日期排列" in client.get("/library?q=retrieval&sort=new").text


def test_date_ranges(client, db, monkeypatch):
    from autolit.web import library

    assert library._months_before(date(2026, 12, 28), 12) == "2025-12-28"
    assert library._months_before(date(2027, 3, 31), 1) == "2027-02-28"
    assert library._months_before(date(2027, 1, 5), 3) == "2026-10-05"

    seed_demo(db)
    day = library._months_before(date.today(), 2)
    make_old(db, 1, day)
    db.execute("UPDATE papers SET published_at = NULL, year = 2020 WHERE id = 2")
    assert 1 not in shown(client, "range=1m") and 1 in shown(client, "range=3m")
    # 快速選項優先於先前填的日期；全部日期會清掉日期。
    assert 1 in shown(client, "range=3m&since=2030-01-01")
    assert len(shown(client, "range=all&since=2030-01-01")) == 10
    html = client.get("/library?range=3m").text
    assert f'value="{library._months_before(date.today(), 3)}"' in html
    assert 'value="3m" aria-pressed="true"' in html and "清除條件" in html
    # 早於收錄範圍時要說明。
    assert f"最早發表於 {day}" in html and "不代表那段時間沒有論文" in html
    assert "最早發表於" not in client.get(f"/library?since={day}").text
    # 只知道年份的不列出，但要說明，並能一起顯示。
    query = "since=2020-03-01&until=2020-06-01"
    html = client.get(f"/library?{query}").text
    assert "另有 1 篇只知道發表年份" in html and "loose=1" in html
    assert shown(client, f"{query}&loose=1") == [2] == shown(client, "until=2020-12-31")
    assert "2020（只知道年份）" in client.get(f"/library?{query}&loose=1").text
    assert client.get("/library?since=2026-13-01").status_code == 404


def test_applied_conditions_stay_visible_when_the_form_is_collapsed(client, db):
    seed_demo(db)
    plain = client.get("/library?list=old").text
    assert "<summary>日期與更多條件</summary>" in plain and "已套用" not in plain
    html = client.get("/library?list=new&range=3m&q=graph&recommended=no&sort=old").text
    applied = html.split("已套用：")[1].split("</p>")[0]
    for text in ("搜尋「graph」", "近三個月", "沒推薦過", "排序：", "清除條件"):
        assert text in applied
    custom = client.get("/library?since=2020-01-01").text
    assert "2020-01-01 到 現在" in custom.split("已套用：")[1]


def test_classics_have_their_own_tab(client, db, settings):
    from autolit.sources import classics

    seed_demo(db)
    make_old(db, 1)
    item = classics.Classic(
        key="1706.00001",
        topic="示範主題",
        why_zh="示範用的說明",
        cited_here=12,
        paper=Paper(
            title="[示範] A classic paper",
            authors=["Demo Author"],
            venue="NeurIPS 2017",
            year=2017,
            pub_status=PubStatus.PUBLISHED,
        ),
    )
    classics.add(db, [item])
    classic = db.one("SELECT max(id) FROM papers")[0]
    html = client.get("/library?list=classic").text
    assert shown(client, "list=classic") == [classic]
    assert "示範用的說明" in html and "12 篇引用它" in html and "示範主題" in html
    assert "只知道年份）" not in html and "尚未審核" not in html and "尚未評估" not in html
    # 不算進舊論文的評估進度，全部論文仍找得到。
    old = client.get("/library?list=old").text
    assert shown(client, "list=old") == [1]
    assert "已評估 0 / 1 篇" in old and "不列入評估" not in old
    assert shown(client, "q=classic") == [classic]
    assert "只供查閱" in client.get(f"/activity/papers/{classic}").text


def test_full_reading_is_shown_with_who_read_it(client, db):
    run_id = seed_demo(db)
    paper_id, other = (
        r["paper_id"] for r in db.all("SELECT paper_id FROM recommendations LIMIT 2")
    )
    assert run_id and "讀過全文的分析" not in client.get("/library").text
    result = {
        "reason_zh": "白話\n全文說明做了什麼\n推測",
        "evidence": [{"quote": "an exact sentence", "source": "fulltext"}],
        "limitation_zh": "只測了一種模型",
        "next_step_zh": "比較兩種寫入方式",
        "closest": [{"paper_id": other, "difference_zh": "評估情境不同"}],
    }
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (?, 'deep', 'claude', 'm', 'v', ?)",
        (paper_id, json.dumps(result)),
    )
    text = client.get("/library").text
    assert text.count("讀過全文的分析（由 Claude 閱讀）") == 1
    for shown in ("全文說明做了什麼", "只測了一種模型", "比較兩種寫入方式", "評估情境不同"):
        assert shown in text
