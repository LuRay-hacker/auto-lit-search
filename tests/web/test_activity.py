from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from autolit.core import activity as recorder
from autolit.core import complete_and_log
from autolit.core.day import day_of
from autolit.core.llm import LLMResult
from autolit.iterate.weekly import exclusive
from autolit.ranking import backlog
from autolit.web import activity
from autolit.web.app import _duration

from .conftest import make_old, seed_demo


class Model:
    name, model = "codex", "test-model"

    def __init__(self, during=None):
        self.during = during

    def complete_json(self, prompt, schema, *, purpose):
        if self.during:
            self.during()
        item = {"id": 1, "relevance": 9, "reason_zh": "第一行\n第二行"}
        return LLMResult(data={"papers": [item]}, provider="codex", model=self.model, seconds=0)


def _run(db):
    return db.execute(
        "INSERT INTO runs (kind, depth, status, started_at) VALUES ('daily', 'full', 'running', ?)",
        (datetime.now(UTC).isoformat(),),
    ).lastrowid


def _step(settings, run_id, name, state, code=None):
    recorder.record(
        activity.folder(settings), "step", run_id=run_id, name=name, state=state, code=code
    )


def _ask(db, during=None):
    prompt = '請評估。\n論文：\n[{"id": 1, "title": "<script>x</script>"}]'
    complete_and_log(db, Model(during), prompt, {}, purpose="abstract", papers=[1, 2])


def test_pages_work_without_any_record(client, settings):
    page = client.get("/activity").text
    assert "目前沒有在執行" in page and "還沒有執行過" in page
    # 還沒有執行紀錄時，也看得到交給每個 AI 的指令。
    assert settings.topics.description.strip().split("\n")[0] in page
    assert client.get("/activity/runs/1").status_code == 404
    assert client.get("/activity/papers/1").status_code == 404
    assert client.get(f"/activity/calls/{'0' * 32}").status_code == 404
    assert client.get("/activity/calls/..%2f..%2fx").status_code == 404


def test_now_shows_step_model_progress_and_papers(client, settings, db):
    seed_demo(db)
    run_id = _run(db)
    seen = []
    with exclusive(settings):
        _step(settings, run_id, "recommend", "start")
        recorder.plan(db, "abstract", [1, 2, 3])
        _ask(db)
        _ask(db, lambda: seen.append(client.get("/activity/now").text))
    [page] = seen
    for text in ("產生推薦", "處理中", "ChatGPT", "已完成 2 / 3 篇", "Verifying Retrieval"):
        assert text in page


def test_stopped_run_is_interrupted_not_running(client, settings, db):
    run_id = _run(db)
    _step(settings, run_id, "recommend", "start")
    call = recorder.Call(activity.folder(settings), "codex", "m", "abstract", [])
    call.start()
    assert "上次停在「產生推薦」" in client.get("/activity/now").text
    page = client.get(f"/activity/runs/{run_id}").text
    assert "中斷" in page and "處理中" not in page
    assert "沒有留下內容" in client.get(f"/activity/calls/{call.id}").text


def test_run_lists_unknown_steps_failures_and_calls(client, settings, db):
    seed_demo(db)
    run_id = _run(db)
    _step(settings, run_id, "new_check", "start")
    _ask(db)
    _step(settings, run_id, "new_check", "end")
    _step(settings, run_id, "fetch", "start")
    _step(settings, run_id, "fetch", "end", "network")
    stats = {
        "steps": {"new_check": {"result": {"x": 1}}, "fetch": {"error": "x", "code": "network"}}
    }
    db.execute(
        "UPDATE runs SET status = 'failed', stats = ? WHERE id = ?", (json.dumps(stats), run_id)
    )
    page = client.get(f"/activity/runs/{run_id}").text
    assert "new_check" in page and "失敗" in page and "評估摘要 2 篇" in page
    assert activity.CODES["network"][0] in page
    [call_id] = activity.calls(activity.events(settings))
    page = client.get(f"/activity/calls/{call_id}").text
    assert "請評估。" in page and "第一行\n第二行" in page and "<script>x" not in page


def test_broken_line_does_not_hide_the_next_event(settings):
    folder = activity.folder(settings)
    recorder.record(folder, "plan", purpose="a", papers=[1])
    [path] = folder.glob("*/events.jsonl")
    with open(path, "ab") as handle:
        handle.write(b'\n{"at": "2026-')
    assert len(activity.events(settings)) == 1
    recorder.record(folder, "plan", purpose="b", papers=[1])
    assert [e["purpose"] for e in activity.events(settings)] == ["a", "b"]


def test_reading_the_lock_never_blocks_the_flow(settings):
    assert not activity.running(settings)
    with exclusive(settings):
        assert activity.running(settings)
    assert not activity.running(settings)
    with exclusive(settings):
        pass


def test_paper_journey(client, settings, db):
    run_id = seed_demo(db)
    for stage, kept, reason in (("prefilter", 1, None), ("abstract", 0, "分數未達門檻")):
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept, reason) "
            "VALUES (?, 1, ?, 0.5, ?, ?)",
            (run_id, stage, kept, reason),
        )
    model = settings.embedding.model
    for pid, vector in ((1, [0.6, 0.8]), (2, [1.0, 0.0])):
        db.execute(
            "INSERT INTO embeddings (paper_id, model, vector) VALUES (?, ?, ?)",
            (pid, model, np.array(vector, dtype=np.float32).tobytes()),
        )
    recorder.save_topic(
        activity.folder(settings),
        model=model,
        description="d",
        terms=["alpha", "beta"],
        vectors=np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32),
    )
    match = activity.TopicMatch().of(db, settings, 1)
    # 整體描述 0.6 與最接近的子題 0.8 各占一半。
    assert match["score"] == pytest.approx(0.7)
    assert (match["rank"], match["total"], match["term"]) == (2, 2, "alpha")
    page = client.get("/activity/papers/1").text
    for text in ("收錄論文", "初步篩選", "分數未達門檻", "列入推薦", "0.70"):
        assert text in page


def test_comparison_of_ranking_methods_is_not_revealed(client, db):
    run_id = seed_demo(db)
    for stage in ("prefilter", "prefilter_candidate"):
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept) "
            "VALUES (?, 1, ?, 0.5, 1)",
            (run_id, stage),
        )
    page = client.get("/activity/papers/1").text
    assert page.count("初步篩選") == 1
    assert "candidate" not in page and "中排第" not in page


def test_verdict_shows_the_model_that_really_answered(client, db):
    seed_demo(db)
    found = db.execute(
        "INSERT INTO feedback (paper_id, context, worth_reading, novelty, extension, reason, rater)"
        " VALUES (1, 'weekly', 1, 2, 2, '示範理由', 'expert')"
    ).lastrowid
    db.execute("INSERT INTO feedback_models VALUES (?, 'backup-model', 'daily')", (found,))
    page = client.get("/activity/papers/1").text
    assert "值得讀" in page and "backup-model" in page and "示範理由" in page


def test_call_is_matched_to_the_result_it_produced():
    at = datetime.now(UTC)
    call = {"purpose": "deep", "state": "ok", "started": at - timedelta(seconds=30), "seconds": 29}
    assert activity._call_at([call], "deep", at) is call
    assert activity._call_at([call], "deep", at + timedelta(hours=1)) is None
    assert activity._call_at([call], "abstract", at) is None


def test_paper_without_fulltext_is_not_described_as_read(client, db):
    run_id = seed_demo(db)
    for stage in ("prefilter", "abstract", "deep", "select"):
        db.execute(
            "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept) "
            "VALUES (?, 1, ?, 0.5, 1)",
            (run_id, stage),
        )
    page = client.get("/activity/papers/1").text
    assert "這篇沒有讀全文，依摘要的分數排名。入選" in page and "全文分析" not in page


def test_new_papers_pass_without_a_rank(client, db):
    run_id = seed_demo(db)
    db.execute("""UPDATE runs SET stats = '{"mode": "daily"}' WHERE id = ?""", (run_id,))
    db.execute(
        "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept) "
        "VALUES (?, 1, 'prefilter', 0.5, 1)",
        (run_id,),
    )
    assert "這篇是新論文，輪到就會評估，不看名次" in client.get("/activity/papers/1").text
    db.execute(
        "INSERT INTO run_candidates (run_id, paper_id, stage, score, kept, reason) "
        "VALUES (?, 2, 'prefilter', 0.4, 0, '初篩排名未進前 1')",
        (run_id,),
    )
    assert "2 篇候選論文中排第 1" in client.get("/activity/papers/1").text
    assert "只挑名次最前面的 1 篇" in client.get("/activity/papers/2").text


def test_reasons_never_look_like_they_reached_the_bar():
    plain = activity.library.plain
    assert plain("新穎加延伸空間 14.96875 分，未達每日推薦門檻 15") == (
        "新穎加延伸空間共 14.9 分，未達推薦標準 15 分"
    )
    assert plain("複查後主題相關度 3，低於門檻").startswith("第二個 AI 也評分後，和主題")
    assert plain("以後新增的原因") == "以後新增的原因"


NOON = datetime(2026, 12, 20, 12, 0).astimezone()


@pytest.fixture
def noon(monkeypatch):
    """紀錄的時間固定在中午。用真正的時間時，剛好跨秒就會對不上資料庫的結果。"""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOON.astimezone(tz) if tz else NOON.replace(tzinfo=None)

    monkeypatch.setattr(recorder, "datetime", Clock)


def _backlog_day(db, evaluated=5):
    """今天的每日流程已結束，之後分批看了幾篇舊論文。資料庫只留下最後一批的篇數。"""
    seed_demo(db)
    stats = {"steps": {"fetch": {"result": {}}, "backlog": {"result": {"evaluated": 2}}}}
    # 和正式資料相同，流程的時間只到秒。
    at = f"{NOON.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"
    run_id = db.execute(
        "INSERT INTO runs (kind, depth, status, started_at, finished_at, stats) "
        "VALUES ('daily', 'full', 'done', ?, ?, ?)",
        (at, at, json.dumps(stats)),
    ).lastrowid
    result = {"relevance": 8, "novelty": 8, "extension": 8, "reason_zh": "a", "grounded": True}
    for pid in range(1, evaluated + 1):
        make_old(db, pid)
        db.execute(
            "INSERT INTO evaluations "
            "(paper_id, stage, provider, model, prompt_version, result, created_at) "
            "VALUES (?, 'abstract', 'codex', 'm', 'v', ?, ?)",
            (pid, json.dumps(result), at),
        )
    return run_id


def _batch(settings, db, run_id, papers):
    _step(settings, run_id, "backlog", "start")
    if papers:
        complete_and_log(db, Model(), "p", {}, purpose="abstract", papers=papers)
    _step(settings, run_id, "backlog", "end")


def _shows_total(client, run_id):
    for path in ("/activity", f"/activity/runs/{run_id}"):
        page = client.get(path).text
        assert "評估 5 篇舊論文" in page, path
    assert page.count("<span>評估舊論文</span>") == 1
    return page


def test_backlog_total_without_any_record(client, db, noon):
    _shows_total(client, _backlog_day(db))


def test_backlog_total_when_records_start_midway(client, settings, db, noon):
    run_id = _backlog_day(db)
    _batch(settings, db, run_id, [5])
    page = _shows_total(client, run_id)
    assert "其中 4 篇沒有詳細紀錄" in page
    # 沒有紀錄的步驟仍照流程順序排在前面。
    assert page.index("<span>抓取論文</span>") < page.index("<span>評估舊論文</span>")


def test_backlog_total_after_records_are_deleted(client, settings, db, noon):
    run_id = _backlog_day(db)
    _batch(settings, db, run_id, [1, 2, 3, 4, 5])
    _shows_total(client, run_id)
    later = NOON.date() + timedelta(days=recorder.KEEP_DAYS + 1)
    recorder.prune(activity.folder(settings), today=later)
    assert not activity.events(settings)
    _shows_total(client, run_id)


def test_many_backlog_batches_are_shown_as_one_step(client, settings, db, noon):
    run_id = _backlog_day(db)
    # 第二批的 AI 漏回一篇，交給它的篇數比完成的多。最後一次檢查時額度用完，沒有事做。
    for papers in ([1, 2, 3], [4, 5, 6], []):
        _batch(settings, db, run_id, papers)
    page = _shows_total(client, run_id)
    assert "2 批" in page and "沒有詳細紀錄" not in page


def test_backlog_total_follows_the_existing_rule(settings, db):
    run_id = _backlog_day(db)
    run = db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
    today = day_of(NOON)
    assert activity._backlog_done(db, run)[0] == backlog.evaluated_on(db, "codex", today) == 5


def test_steps_without_a_record_keep_the_flow_order(client, settings, db):
    run_id = _run(db)
    names = ("fetch", "recommend", "expert", "backup")
    stats = {"steps": {name: {"result": None} for name in names}}
    db.execute("UPDATE runs SET stats = ? WHERE id = ?", (json.dumps(stats), run_id))
    _step(settings, run_id, "expert", "start")
    _step(settings, run_id, "expert", "end")
    found = activity.run_detail(db, settings, run_id)["steps"]
    assert [step["name"] for step in found] == list(names)


def _many_batches(settings, db, monkeypatch, count):
    """從 23:00 起每 5 分鐘一批，跨過午夜。第 2 批失敗，第 3 批沒有詳細紀錄，最後兩批同一分鐘。"""
    seed_demo(db)
    start = datetime(2026, 12, 20, 23, 0).astimezone()
    stamp = lambda at: f"{at.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"  # noqa: E731
    run_id = db.execute(
        "INSERT INTO runs (kind, depth, status, started_at, finished_at) "
        "VALUES ('daily', 'full', 'done', ?, ?)",
        (stamp(start - timedelta(hours=2)), stamp(start - timedelta(hours=1))),
    ).lastrowid
    clock = {}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["at"].astimezone(tz) if tz else clock["at"].replace(tzinfo=None)

    monkeypatch.setattr(recorder, "datetime", Clock)
    for index in range(count):
        at = start + timedelta(minutes=5 * index)
        if index == count - 1:
            at -= timedelta(minutes=5) - timedelta(seconds=30)
        clock["at"] = at
        _step(settings, run_id, "backlog", "start")
        if index != 2:
            call = recorder.Call(activity.folder(settings), "codex", "m", "abstract", [index + 1])
            call.start()
            error = "x" if index == 1 else None
            call.end(db, prompt="p", reply={}, error=error, seconds=1, model="m")
        clock["at"] = at + timedelta(seconds=20)
        if index != 1:
            pid = index + 1
            db.execute(
                "INSERT OR IGNORE INTO papers (id, title, title_key, pub_status) VALUES (?, ?, ?, 'published')",
                (pid, f"t{pid}", f"t{pid}"),
            )
            make_old(db, pid)
            db.execute(
                "INSERT INTO evaluations "
                "(paper_id, stage, provider, model, prompt_version, result, created_at) "
                "VALUES (?, 'abstract', 'codex', 'm', 'v', '{}', ?)",
                (pid, stamp(clock["at"])),
            )
        _step(settings, run_id, "backlog", "end", "timeout" if index == 1 else None)
    return run_id


def test_few_batches_say_what_each_one_did(client, settings, db, monkeypatch):
    run_id = _many_batches(settings, db, monkeypatch, 5)
    page = client.get(f"/activity/runs/{run_id}").text
    assert "後來已接著做" in page and "沒有完成的論文" in page
    assert page.count("沒有詳細紀錄") == 1
    assert "（第 4 批）" in page and "（第 5 批）" in page and "（第 1 批）" not in page
    assert "23:00 到 24:00" not in page


def test_many_batches_are_grouped_by_hour(client, settings, db, monkeypatch):
    run_id = _many_batches(settings, db, monkeypatch, 16)
    [step] = activity.run_detail(db, settings, run_id)["steps"]
    assert [(len(h["batches"]), h["text"]) for h in step["hours"]] == [
        (12, "評估 11 篇"),
        (4, "評估 4 篇"),
    ]
    assert step["hours"][0]["bad"] == [("failed", "1 批失敗，後來已接著做")]
    page = client.get(f"/activity/runs/{run_id}").text
    # 跨過午夜的時間都寫出日期。
    assert "23:00 到 12 月 21 日 00:10" in page
    assert "12 月 21 日 00:00 到 01:00" in page


def test_cancelled_review_and_tool_checks_have_clear_names():
    from autolit.web import activity

    assert activity.step_label("review") == "第二個模型複查（已取消）"
    assert "命令列工具" in activity.step_label("tools")
    base = {"version": "0.181.0", "updated": False}
    assert "沒有更換" in activity._tools_text(base)
    assert "0.180.0 更新到 0.181.0" in activity._tools_text(
        base | {"updated": True, "from": "0.180.0"}
    )
    assert "0.182.0 沒有通過測試" in activity._tools_text(base | {"rejected": "0.182.0"})


def test_coverage_check_is_explained(client, db):
    run_id = _run(db)
    result = {"until": "2026-12-24", "checked": 2772, "added": 15}
    entry = {"result": result | {"note": "只用向量"}}
    text = activity._outcome(db, None, "coverage", entry, None)
    assert text == "看過 2,772 篇 arXiv 新論文，補進 15 篇。只用向量"
    waiting = {"result": {"code": "few_examples", "note": "還太少，暫時沒有檢查"}}
    assert activity._outcome(db, None, "coverage", waiting, None) == "還太少，暫時沒有檢查"
    steps = json.dumps({"steps": {"coverage": entry}})
    db.execute("UPDATE runs SET stats = ?, status = 'done' WHERE id = ?", (steps, run_id))
    page = client.get(f"/activity/runs/{run_id}").text
    assert "漏抓檢查" in page and "補進 15 篇" in page
    seed_demo(db)
    db.execute("INSERT INTO coverage_papers (paper_id, score) VALUES (1, 1)")
    assert "由每週的漏抓檢查補進" in client.get("/activity/papers/1").text


def test_every_step_and_purpose_has_a_chinese_name():
    """程式新增步驟或呼叫模型的用途時，執行紀錄頁不能顯示英文代號。"""
    from pathlib import Path

    import autolit
    from autolit.iterate.status import STEPS
    from autolit.web import activity

    root = Path(autolit.__file__).parent
    code = "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))
    purposes = set(re.findall(r'purpose="(\w+)"', code))
    names = set(re.findall(r'\bstep\(\s*"(\w+)"', code)) | set(STEPS)
    assert {"abstract", "expert", "update_check"} <= purposes and {"tools", "fetch"} <= names
    for label in [*map(activity.step_label, names), *(activity.PURPOSES[p] for p in purposes)]:
        assert re.search(r"[\u4e00-\u9fff]", label), label


def test_durations_stay_on_one_line_and_skip_zeros():
    found = [_duration(s).replace("\u00a0", "~") for s in (0.4, 42, 90, 300, 3600, 3725)]
    assert found == ["不到 1 秒", "42~秒", "1~分~30~秒", "5~分", "1~小時", "1~小時~2~分"]


def test_large_counts_use_thousands_separators():
    results = {("abstract", pid) for pid in range(1234)}
    assert activity._backlog_words(results) == "評估 1,234 篇"
