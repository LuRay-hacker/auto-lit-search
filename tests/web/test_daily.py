from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from .conftest import seed_demo


def daily_run(db, positions: list[int], days_ago: int = 0, status: str = "done") -> int:
    """建立一次每日推薦，論文取自示範清單。"""
    when = f"{datetime.now(UTC) - timedelta(days=days_ago):%Y-%m-%dT%H:%M:%SZ}"
    run_id = db.execute(
        "INSERT INTO runs (kind, depth, status, stats, started_at, finished_at) "
        "VALUES ('recommend', 'deep', ?, ?, ?, ?)",
        (status, json.dumps({"mode": "daily"}), when, when),
    ).lastrowid
    for position, paper_id in enumerate(positions, 1):
        db.execute(
            "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
            "VALUES (?, ?, ?, 'ranked', '每日理由')",
            (run_id, paper_id, position),
        )
    return run_id


def label(days_ago: int) -> str:
    day = datetime.now().astimezone() - timedelta(days=days_ago)
    return f"{day.month} 月 {day.day} 日"


def test_merges_seven_days_with_dates(client, db):
    weekly = seed_demo(db)
    old = daily_run(db, [5], days_ago=7)
    daily_run(db, [3, 4], days_ago=6)
    daily_run(db, [], days_ago=2)
    today = daily_run(db, [1])
    html = client.get("/").text
    assert html.count('<article class="paper"') == 3 and "近 7 天推薦 3 篇" in html
    assert f"{label(0)}（今天）" in html and label(6) in html
    assert html.index("Verifying Retrieval") < html.index("Reranking with")
    assert "這一天沒有達到門檻的論文" in html and "今天沒有達到門檻" not in html
    # 標記要記在論文所屬的那一次推薦。
    assert html.count(f'data-run="{today}"') == 1
    # 每週清單和更早的每日清單仍找得到。
    assert f'href="/runs/{weekly}"' in html and f'href="/runs/{old}"' in html
    assert client.get(f"/runs/{old}").text.count('<article class="paper"') == 1
    assert client.get(f"/runs/{weekly}").text.count('<article class="paper"') == 10


def test_empty_day_is_not_an_error(client, db):
    daily_run(db, [])
    html = client.get("/").text
    assert "今天沒有達到門檻的論文" in html
    assert "沒有完成" not in html and "還沒有推薦清單" not in html and "已標記" not in html


def test_today_not_run_yet(client, db):
    seed_demo(db)
    daily_run(db, [1], days_ago=1)
    assert "今天的推薦還沒產生" in client.get("/").text


def test_newer_weekly_list_is_shown_as_before(client, db):
    daily_run(db, [], days_ago=1)
    seed_demo(db)
    html = client.get("/").text
    assert "10 篇推薦論文" in html and "近 7 天" not in html


def test_daily_list_does_not_reveal_ranker_version(client, db):
    seed_demo(db)
    daily_run(db, [1, 2])
    before = client.get("/").text
    db.execute("INSERT INTO ranker_versions (id, note, status) VALUES (777, '機密', 'candidate')")
    db.execute("UPDATE recommendations SET ranker_version_id = 777 WHERE paper_id = 1")
    assert client.get("/").text == before
