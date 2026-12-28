"""失敗時首頁要說清楚哪裡失敗、有什麼影響、該做什麼。"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from autolit.core.day import day_of

from .conftest import seed_demo


def flow(db, state: str = "done", *, error: str | None = None, failures: int = 0, **status) -> None:
    stats: dict = {}
    if status:
        stats["status"] = {"version": 1, "sources": {}, "steps": {}, "quota": [], **status}
    if failures:
        stats["failures"] = {"day": str(day_of(datetime.now(UTC))), "count": failures}
    now = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"
    db.execute(
        "INSERT INTO runs (kind, status, error, stats, started_at, finished_at) "
        "VALUES ('daily', ?, ?, ?, ?, ?)",
        (state, error, json.dumps(stats), now, now),
    )


def step(state: str, code: str | None = None, message: str | None = None) -> dict:
    return {"state": state, "code": code, "message": message}


@pytest.mark.parametrize(
    ("name", "title", "effect"),
    [
        ("fetch", "抓取論文沒有成功", "可能漏掉新論文"),
        ("review", "第二個模型複查沒有成功", "沒有經過複查"),
        ("expert", "AI 專家判斷沒有成功", "還沒有 AI 專家的判斷"),
        ("proposals", "研究提案沒有成功", "沒有新的研究方向"),
        ("backup", "備份沒有成功", "沒有完成備份"),
        ("notify", "Windows 通知沒有成功", "沒有跳出通知"),
    ],
)
def test_each_failed_step_is_explained(client, db, name, title, effect):
    seed_demo(db)
    flow(db, steps={name: step("failed", "model", "RAW-MESSAGE")})
    html = client.get("/").text
    notice = html.split('<div class="notice"')[1].split("系統狀態")[0]
    assert title in notice and effect in notice and "AI 模型沒有回應" in notice
    # 原始訊息預設收合。
    assert "<details><summary>原始訊息</summary><p>RAW-MESSAGE</p></details>" in notice
    assert "有 1 個問題" in html


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        ("ollama", "無法計算向量，請確認 Ollama 已啟動", "請開啟 Ollama"),
        ("quota", "剩 9%", "額度恢復後會照常執行"),
        ("quota_unknown", "讀不到", "避免產生費用"),
        ("storage", "disk full", "磁碟還有空間"),
        ("something-new", "x", "沒有預期到的錯誤"),
        (None, None, "沒有預期到的錯誤"),
    ],
)
def test_failed_flow_says_what_to_do(client, db, code, message, expected):
    seed_demo(db)
    flow(db, "failed", error=message, steps={"recommend": step("failed", code, message)})
    html = client.get("/").text
    assert "產生推薦沒有成功" in html and expected in html and "今天已失敗" not in html


def test_three_failures_in_a_day(client, db):
    flow(db, "failed", failures=3, steps={"recommend": step("failed", "network", "x")})
    html = client.get("/").text
    assert "今天已失敗 3 次，不會再自動重試" in html and "uv run autolit daily" in html


def test_failed_sources_are_named(client, db):
    seed_demo(db)
    source = {"state": "failed", "last_success": "2026-12-20", "code": "network", "message": "逾時"}
    waiting = {"state": "not_published", "last_success": None, "code": None, "message": "未公開"}
    flow(
        db,
        sources={"arxiv": source, "acl:emnlp-2026": waiting, "paperlists:iclr2026": source},
        steps={"fetch": step("partial", "network", "部分失敗")},
    )
    html = client.get("/").text
    assert "arXiv、ICLR 2026 沒有抓取成功" in html and "有 1 個問題" in html
    assert "EMNLP 2026" in html and "名單尚未公開" in html and "2026-12-20" in html


def test_healthy_status(client, db):
    seed_demo(db)
    flow(
        db,
        steps={"fetch": step("ok"), "proposals": step("skipped")},
        quota=[{"provider": "codex", "window": "ChatGPT 5 小時", "remaining": 0.84}],
        backlog={"remaining": 2013, "evaluated": 0, "limit": 0, "code": "quota", "finish_on": None},
    )
    html = client.get("/").text
    assert '<div class="notice"' not in html and "上次成功" in html
    assert "ChatGPT 5 小時：剩 84%" in html and "這次不需要" in html
    assert "2013 篇" in html and "比平常少：AI 額度快用完" in html and "None" not in html


def test_coverage_check_is_explained(client, db):
    seed_demo(db)
    week = {"since": "2027-01-01", "until": "2027-01-07", "checked": 3031, "caught": 133}
    total = {"total_added": 25, "judged": 20, "relevant": 14, "waiting": 5}
    terms = [{"term": "evidence ledger", "papers": 3, "weekly": 1}]
    flow(db, coverage={**week, **total, "added": 12, "suggestions": terms})
    html = client.get("/").text
    assert "的 3031 篇：關鍵字收到 133 篇，另外補進 12 篇" in html
    assert "還有 5 篇在排隊等待評估" in html
    assert "已評估 20 篇，其中 14 篇確實切題" in html and "evidence ledger" in html
    flow(db, coverage=None)
    assert "有沒有漏抓論文" not in client.get("/").text


def test_waiting_coverage_check_says_why(client, db):
    seed_demo(db)
    flow(db, steps={"coverage": step("partial", "few_examples", "x")}, coverage=None)
    html = client.get("/").text
    assert "漏抓檢查還沒開始" in html and "評估的論文夠多後會自動開始" in html
    assert "已評估的切題論文還太少，暫時沒有檢查" in html


def test_models_in_use(client, db):
    seed_demo(db)

    def model(role: str, provider: str, name: str, **change) -> dict:
        used = {"role": role, "provider": provider, "model": name, "configured": name}
        return {**used, "fallback": False, "new_models": [], **change}

    usual = model("primary", "codex", "gpt-a")
    flow(db, models=[usual, model("reviewer", "antigravity", "gemini-a")])
    html = client.get("/").text
    assert "主要分析：gpt-a" in html and "複查與 AI 專家：gemini-a" in html
    assert "備用模型" not in html and "新模型" not in html
    backup = model("reviewer", "antigravity", "gemini-b", configured="gemini-a", fallback=True)
    flow(db, models=[{**usual, "new_models": ["gpt-b"]}, backup])
    html = client.get("/").text
    summary = html.split("系統狀態：")[1].split("</summary>")[0]
    assert "有新模型可用" in summary and "正在使用備用模型" in summary
    assert "gemini-a 目前不能用" in html and "改用 gemini-b" in html and "gpt-b" in html
    # 只是提醒，不算問題。
    assert '<div class="notice"' not in html and "個問題" not in html


def test_old_records_without_status(client, db):
    seed_demo(db)
    flow(db)
    assert "沒有留下詳細狀態" in client.get("/").text
    flow(db, "failed", error="舊錯誤")
    html = client.get("/").text
    assert "流程沒有完成" in html and "舊錯誤" in html


def test_list_without_review_says_so(client, db):
    run_id = seed_demo(db, depth="deep")
    assert "沒有經過第二個模型複查" not in client.get(f"/runs/{run_id}").text
    db.execute("""UPDATE runs SET stats = '{"reviewed": 0, "review_error": "agy"}'""")
    assert "沒有經過第二個模型複查" in client.get(f"/runs/{run_id}").text


def test_next_check(client, monkeypatch):
    from autolit.iterate import schedule

    task = {"next": "12/29/2026 09:45:00", "mode": "daily"}
    monkeypatch.setattr(schedule, "status", lambda: task)
    assert "2026 年 12 月 29 日 09:45" in client.get("/status/next").text
    task["next"] = "其他格式"
    assert "其他格式" in client.get("/status/next").text
    monkeypatch.setattr(schedule, "status", lambda: None)
    assert "沒有開啟自動執行" in client.get("/status/next").text

    def fail():
        raise RuntimeError("壞了")

    monkeypatch.setattr(schedule, "status", fail)
    html = client.get("/status/next").text
    assert "無法查詢" in html and "壞了" in html


@pytest.mark.parametrize("whole_step", [True, False])
def test_reads_what_the_daily_flow_really_writes(client, db, settings, whole_step):
    """用正式寫入狀態的程式產生資料，確認雙方的格式一致。"""
    from autolit.iterate import status

    run_id = seed_demo(db, depth="deep")
    fetch = (
        {"error": "連線逾時", "code": "network"}
        if whole_step
        else {"result": {"cloud": {"errors": {"arxiv": "連線逾時"}}, "full": False}}
    )
    steps = {
        "fetch": fetch,
        "recommend": {"result": run_id},
        "expert": {"error": "額度不足", "code": "quota"},
    }
    flow(db, "failed")
    flow_id = db.one("SELECT max(id) FROM runs")[0]
    db.execute("UPDATE runs SET stats = ? WHERE id = ?", (json.dumps({"steps": steps}), flow_id))
    status.update(db, settings, flow_id)
    html = client.get("/").text
    assert "沒有抓取成功" in html and "AI 專家判斷沒有成功" in html
    assert html.split("系統狀態：")[0].count("連線逾時") == 1
    assert ("個來源 沒有抓取成功" in html) is whole_step


def test_failed_review_is_explained_once(client, db):
    from .test_daily import daily_run

    seed_demo(db)
    note = "有推薦沒有經過第二個模型複查"
    daily_run(db, [2], days_ago=2, review_error="agy")
    daily_run(db, [1], review_error="agy")
    assert client.get("/").text.count(note) == 2
    # 上方通知已說明今天的失敗，清單只留下前天的說明。
    flow(db, steps={"review": step("failed", "model", "agy")})
    html = client.get("/").text
    assert "第二個模型複查沒有成功" in html and html.count(note) == 1
    assert note not in html.split('<details class="day"')[1]


def test_every_step_has_a_chinese_name():
    from autolit.iterate.status import STEPS
    from autolit.web import status

    assert set(STEPS) <= status.STEPS.keys()


def test_partial_review_does_not_say_the_list_was_unreviewed(client, db):
    from .test_daily import daily_run

    seed_demo(db)
    daily_run(db, [1, 2], reviewed=15, review_waiting=0)
    assert "隔天複查" not in client.get("/").text
    daily_run(db, [1, 2], reviewed=20, review_waiting=10, review_more_error="剩 9%")
    # 只是當天的複查名額用完，屬於正常情況。
    flow(db, steps={"review": step("ok")})
    html = client.get("/").text
    assert '<div class="notice"' not in html
    assert "還有 10 篇達標的論文留到隔天複查" in html
    flow(db, steps={"review": step("partial", "quota", "還有 10 篇達標的論文沒複查：剩 9%")})
    html = client.get("/").text
    notice = html.split('<div class="notice"')[1].split("系統狀態")[0]
    assert "第二個模型複查只完成一部分" in notice and "AI 額度快用完" in notice
    assert "推薦的論文都已複查" in notice and "沒有經過" not in html
    # 較早一次整批沒複查時，清單裡仍要說明，不能被部分完成的提示蓋掉。
    db.execute(
        "UPDATE runs SET stats = json_set(stats, '$.review_error', 'agy') WHERE kind = 'recommend'"
    )
    assert "沒有經過第二個模型複查" in client.get("/").text
