from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from autolit.core.day import day_of

from .conftest import TOPICS, make_old, seed_demo, seed_proposal

TITLE = TOPICS[0]


def daily_run(
    db, positions: list[int], days_ago: int = 0, status: str = "done", **stats: Any
) -> int:
    """建立一次每日推薦，論文取自示範清單。"""
    when = f"{datetime.now(UTC) - timedelta(days=days_ago):%Y-%m-%dT%H:%M:%SZ}"
    run_id = db.execute(
        "INSERT INTO runs (kind, depth, status, stats, started_at, finished_at) "
        "VALUES ('recommend', 'deep', ?, ?, ?, ?)",
        (status, json.dumps({"mode": "daily", **stats}), when, when),
    ).lastrowid
    for position, paper_id in enumerate(positions, 1):
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
            "VALUES (?, ?, ?, 'ranked', '每日理由')",
            (run_id, paper_id, position),
        )
    return run_id


def flow(db, arxiv: str = "ok", days_ago: int = 0) -> None:
    """建立每日流程紀錄。推薦清單要有當天的抓取結果，才能判斷有沒有新論文。"""
    when = f"{datetime.now(UTC) - timedelta(days=days_ago):%Y-%m-%dT%H:%M:%SZ}"
    status = {"version": 1, "sources": {"arxiv": {"state": arxiv, "last_success": None}}}
    db.execute(
        "INSERT INTO runs (kind, status, stats, started_at, finished_at) "
        "VALUES ('daily', 'done', ?, ?, ?)",
        (json.dumps({"status": status}), when, when),
    )


def label(days_ago: int) -> str:
    day = day_of(datetime.now().astimezone() - timedelta(days=days_ago))
    return f"{day.month} 月 {day.day} 日"


def test_merges_seven_days_with_dates(client, db):
    weekly = seed_demo(db)
    old = daily_run(db, [5], days_ago=7)
    daily_run(db, [3, 4], days_ago=6)
    daily_run(db, [], days_ago=2)
    today = daily_run(db, [1])
    html = client.get("/").text
    assert html.count('<article class="paper"') == 3 and "推薦了 3 篇新論文" in html
    assert f"{label(0)}（今天）" in html and label(6) in html
    assert html.index("Verifying Retrieval") < html.index("Reranking with")
    assert "這一天沒有達到門檻的新論文" in html and "今天沒有達到門檻" not in html
    # 標記要記在論文所屬的那一次推薦。
    assert html.count(f'data-run="{today}"') == 1
    # 每週清單和更早的每日清單仍找得到。
    assert f'href="/runs/{weekly}"' in html and f'href="/runs/{old}"' in html
    assert client.get(f"/runs/{old}").text.count('<article class="paper"') == 1
    assert client.get(f"/runs/{weekly}").text.count('<article class="paper"') == 10


def test_empty_day_is_not_an_error(client, db):
    daily_run(db, [])
    html = client.get("/").text
    assert "今天沒有達到門檻的新論文" in html
    assert "沒有完成" not in html and "還沒有推薦清單" not in html and "AI 專家" not in html


def test_today_not_run_yet(client, db):
    seed_demo(db)
    daily_run(db, [1], days_ago=1)
    assert "今天的推薦還沒產生" in client.get("/").text


def test_newer_weekly_list_does_not_replace_the_daily_page(client, db):
    daily_run(db, [], days_ago=1)
    run_id = seed_demo(db)
    html = client.get("/").text
    assert "每日新論文</h1>" in html and TITLE not in html and f'href="/runs/{run_id}"' in html
    assert "10 篇推薦論文" in client.get(f"/runs/{run_id}").text


def test_old_papers_move_to_their_own_area(client, db):
    seed_demo(db)
    make_old(db, 1)
    run_id = daily_run(db, [1, 2])
    html = client.get("/").text
    assert html.count("<article") == 1 and 'data-paper="2"' in html
    assert "推薦了 1 篇新論文" in html and "另有 1 篇較早發表的" in html
    # 推薦紀錄保留，在原本的清單仍看得到，並標明是舊論文。
    record = client.get(f"/runs/{run_id}").text
    assert record.count("<article") == 2 and record.count('data-copy="tag">舊論文</span>') == 1
    # 只有舊論文的日子，不能說成有新論文。
    make_old(db, 2)
    html = client.get("/").text
    assert "<article" not in html and "今天沒有達到門檻的新論文" in html


def test_home_points_to_research_directions(client, db):
    seed_demo(db)
    daily_run(db, [2])
    assert 'class="directions"' not in client.get("/").text
    proposal_id = seed_proposal(db)
    assert "新提案：" in client.get("/").text
    db.execute("UPDATE proposals SET status = 'kept'")
    html = client.get("/").text
    assert "近 7 天沒有新的提醒" in html and "新提案：" not in html
    for paper_id, relation, day in [
        (5, "solves", "now"),
        (6, "partial", "now"),
        (7, "related", "now"),
        (8, "partial", "-9 days"),
    ]:
        db.execute(
            "INSERT INTO proposal_matches (proposal_id, paper_id, relation, why_zh, quote, "
            "similarity, model, created_at) VALUES (?, ?, ?, 'x', 'x', 0.5, 'x', "
            "strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?))",
            (proposal_id, paper_id, relation, day if day != "now" else "0 days"),
        )
    html = client.get("/").text
    assert "找到 2 篇可能相關的新研究，其中 1 篇可能已經解決" in html
    assert f'href="/proposals#direction-{proposal_id}"' in html
    assert f'id="direction-{proposal_id}"' in client.get("/proposals").text


def test_daily_list_does_not_reveal_ranker_version(client, db):
    seed_demo(db)
    daily_run(db, [1, 2])
    before = client.get("/").text
    db.execute("INSERT INTO ranker_versions (id, note, status) VALUES (777, '機密', 'candidate')")
    db.execute("UPDATE recommendations SET ranker_version_id = 777 WHERE paper_id = 1")
    assert client.get("/").text == before


def test_reason_separates_paper_content_from_guess(client, db):
    seed_demo(db)
    daily_run(db, [1, 2])
    text = "白話\n做法\n延伸"
    db.execute("UPDATE recommendations SET reason_zh = ? WHERE paper_id = 1", (text,))
    new, old = client.get("/").text.split("</article>")[:2]
    assert new.count('data-copy="text">白話</p>') == 1 and "每日理由。</p>" in old
    assert (
        new.index('data-copy="text">白話</p>')
        < new.index("論文做了什麼")
        < new.index("<p>做法</p>")
    )
    assert new.index("不是論文的結論）") < new.index("<p>延伸</p>")
    # 舊評估只有一行，整段顯示並註明後半段是推測。
    assert "<p>每日理由</p>" in old and "是系統的推測，不是論文的結論" in old
    assert "論文做了什麼" not in old and "是系統的推測，不是論文的結論" not in new
    assert "先比主題相關度，再比本地初篩分數" in client.get("/").text


def test_only_latest_day_with_papers_is_open(client, db):
    seed_demo(db)
    daily_run(db, [4, 5], days_ago=2)
    daily_run(db, [2, 3], days_ago=1)
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) "
        "VALUES (2, 'weekly', 'expert', 1), (4, 'weekly', 'expert', 0), (5, 'weekly', 'expert', 1)"
    )
    html = client.get("/").text
    # 今天還沒有結果時，展開前一天，不讓整頁都是收合的。
    assert html.count('<details class="day"') == 2
    assert html.count('<details class="day" open>') == 1
    opened, closed = html.split('<details class="day"')[1:]
    assert label(1) in opened and "2 篇 · AI 專家認為值得讀 1 篇，1 篇尚未判斷" in opened
    assert label(2) in closed and "2 篇 · AI 專家認為值得讀 1 篇<" in closed
    assert "AI 專家認為值得讀 2 篇，1 篇尚未判斷</p>" in html


@pytest.mark.parametrize(
    ("counts", "shown"), [([0], True), ([0, 0], True), ([0, 3], False), ([0, None], False)]
)
def test_says_when_no_new_arxiv_papers(client, db, counts, shown):
    seed_demo(db)
    flow(db)
    for number, count in enumerate(counts, 1):
        daily_run(db, [number], **({} if count is None else {"new_arxiv": count}))
    html = client.get("/").text
    assert ("今天沒有新的 arXiv 論文，以下是先前收錄、現在才評估的新論文。" in html) is shown


@pytest.mark.parametrize("states", [["failed"], ["not_due"], [], ["ok", "failed"]])
def test_failed_fetch_is_not_called_no_new_papers(client, db, states):
    seed_demo(db)
    for state in states:
        flow(db, state)
    daily_run(db, [1], new_arxiv=0)
    html = client.get("/").text
    assert "沒有新的 arXiv 論文" not in html
    assert ("今天的 arXiv 沒有抓取成功" in html) is (states == ["failed"])


def test_past_day_wording_and_waiting_papers(client, db):
    seed_demo(db)
    flow(db, days_ago=1)
    flow(db)
    daily_run(db, [3], days_ago=1, new_arxiv=0, new_waiting=90)
    daily_run(db, [1], new_arxiv=5, new_waiting=12)
    html = client.get("/").text
    assert "這一天沒有新的 arXiv 論文" in html and "今天沒有新的 arXiv" not in html
    assert "還有 12 篇新論文排在之後幾天評估。" in html and "還有 90 篇" not in html
    daily_run(db, [2], new_arxiv=0, new_waiting=0)
    assert "排在之後幾天評估" not in client.get("/").text


def test_empty_day_does_not_mention_earlier_papers(client, db):
    daily_run(db, [], new_arxiv=0, new_waiting=0)
    html = client.get("/").text
    assert "今天沒有達到門檻的新論文" in html and "以下是先前收錄" not in html


def test_day_starts_at_five_like_the_schedule(client, db):
    seed_demo(db)
    run_id = daily_run(db, [1], days_ago=2)
    for hour, days_ago in [(4, 3), (5, 2)]:
        moment = (datetime.now().astimezone() - timedelta(days=2)).replace(hour=hour, minute=30)
        when = f"{moment.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"
        db.execute("UPDATE runs SET finished_at = ? WHERE id = ?", (when, run_id))
        day = moment.date() - timedelta(days=days_ago - 2)
        assert f"{day.month} 月 {day.day} 日</h2>" in client.get("/").text


def rescue(db, paper_id: int, worth: int) -> None:
    """AI 專家看過一篇分數略低的新論文，值得讀的補進最近一次推薦。"""
    feedback_id = db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) "
        "VALUES (?, 'weekly', 'expert', ?)",
        (paper_id, worth),
    ).lastrowid
    db.execute(
        "INSERT INTO feedback_models (feedback_id, model, purpose) VALUES (?, 'x', 'rescue')",
        (feedback_id,),
    )
    if worth:
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
            "SELECT max(id), ?, 99, 'explore', '補選理由' FROM runs WHERE kind = 'recommend'",
            (paper_id,),
        )


def test_rescued_papers_are_labelled_and_counted_apart(client, db):
    seed_demo(db)
    daily_run(db, [1, 2])
    db.execute(
        "INSERT INTO feedback (paper_id, context, rater, worth_reading) "
        "VALUES (1, 'weekly', 'expert', 1), (2, 'weekly', 'expert', 0)"
    )
    assert "補選" not in client.get("/").text
    assert "還沒有看過任何一篇" in client.get("/quality").text
    rescue(db, 3, 1)
    rescue(db, 4, 0)
    html = client.get("/").text
    assert "推薦了 2 篇新論文，另外 1 篇由 AI 專家補選" in html
    assert "AI 專家認為值得讀 1 篇，另外補選 1 篇" in html
    card = next(c for c in html.split("<article")[1:] if 'data-paper="3"' in c)
    assert '<span class="tag partial">AI 專家補選</span>' in card.split("</summary>")[0]
    assert "所以補進來" in card and "刻意探索" not in html
    assert html.count('<span class="tag partial">AI 專家補選</span>') == 1
    quality = client.get("/quality").text
    assert "判斷過 2 篇，認為值得讀的有 1 篇（50%）" in quality
    assert "目前看過 2 篇，認為值得讀的有 1 篇（50%）" in quality and "自動停止" not in quality


def test_control_papers_added_to_the_list_are_labelled_too(client, db):
    # 隨機對照抽到而補進推薦的，只記在 runs.stats，slot 不一定是 explore。
    seed_demo(db)
    daily_run(db, [1, 2], rescued=[2])
    html = client.get("/").text
    card = next(c for c in html.split("<article")[1:] if 'data-paper="2"' in c)
    assert "AI 專家補選" in card and html.count('<span class="tag partial">AI 專家補選</span>') == 1
    # 以前刻意探索的不會誤標。
    old = client.get("/runs/1").text
    assert old.count("刻意探索") == 2


def test_says_when_rescue_has_stopped(client, db, monkeypatch):
    from autolit.iterate import expert

    seed_demo(db)
    daily_run(db, [1])
    monkeypatch.setattr(expert, "_RESCUE_TRIAL", 2)
    rescue(db, 3, 0)
    rescue(db, 4, 0)
    html = client.get("/quality").text
    assert "補選已自動停止：值得讀的比例低於 10%" in html


def test_shows_papers_left_out_because_the_list_was_full(client, db):
    from autolit.ranking.pipeline import SLOTS_FULL

    seed_demo(db)
    db.execute("DELETE FROM recommendations")
    today = daily_run(db, [1, 2])
    earlier = daily_run(db, [3], days_ago=1)
    assert "也達到推薦門檻" not in client.get("/").text
    for run_id, paper_id in ((today, 4), (today, 5), (earlier, 6), (earlier, 2)):
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, kept, reason) "
            "VALUES (?, ?, 'select', 0, ?)",
            (run_id, paper_id, SLOTS_FULL),
        )
    html = client.get("/").text
    assert "另有 2 篇也達到推薦門檻，但今天名額已滿，還沒由第二個模型複查。" in html
    # 隔天已經補進推薦的不再算。
    assert "另有 1 篇也達到推薦門檻，但當天名額已滿，還沒由第二個模型複查。" in html

    def listed(url: str) -> set[str]:
        return set(re.findall(r'<article class="paper" data-paper="(\d+)"', client.get(url).text))

    links = re.findall(r'href="(/library\?list=full&[^"]+)"', html)
    assert [listed(link.replace("&amp;", "&")) for link in links] == [{"4", "5"}, {"6"}]
    assert listed("/library?list=full") == {"4", "5", "6"}
    result = {"relevance": 9, "novelty": 9, "extension": 9, "grounded": True, "reason_zh": "白話"}
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (4, 'abstract', 'codex', 'x', 'x', ?)",
        (json.dumps(result),),
    )
    reason = "日達到推薦門檻，但當天名額已滿"
    assert f"{reason}，還沒由第二個模型複查</p>" in client.get("/library?list=full").text
    # 複查過的不寫後半句。
    db.execute(
        "INSERT INTO evaluations (paper_id, stage, provider, model, prompt_version, result) "
        "VALUES (4, 'review', 'antigravity', 'x', 'x', '{}')"
    )
    assert f"{reason}</p>" in client.get("/library?list=full").text
    assert "名額已滿，其中 1 篇還沒由第二個模型複查" in client.get("/").text
    assert client.get("/library?list=full&runs=1;2").status_code == 404


def test_twenty_good_papers_show_fifteen_and_link_to_the_other_five(client, db):
    from autolit.core import Paper, PubStatus, upsert_paper
    from autolit.ranking.pipeline import SLOTS_FULL

    ids = [
        upsert_paper(
            db,
            Paper(title=f"[示範] {i}", abstract="x", year=2026, pub_status=PubStatus.PREPRINT),
            source="demo",
            external_id=str(i),
        )[0]
        for i in range(20)
    ]
    run_id = daily_run(db, ids[:15])
    for paper_id in ids[15:]:
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, kept, reason) "
            "VALUES (?, ?, 'deep', 0, ?)",
            (run_id, paper_id, SLOTS_FULL),
        )
    html = client.get("/").text
    assert html.count('<article class="paper"') == 15 and "另有 5 篇也達到推薦門檻" in html
    link = re.search(r'href="(/library\?list=full&[^"]+)"', html)[1].replace("&amp;", "&")
    found = re.findall(r'<article class="paper" data-paper="(\d+)"', client.get(link).text)
    assert sorted(map(int, found)) == ids[15:]
