from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from autolit import llm, sources
from autolit.core import LLMError, Paper, PubStatus, QuotaExhausted, excluded_papers, upsert_paper
from autolit.core.day import day_start
from autolit.core.llm import FakeProvider
from autolit.core.settings import LLM
from autolit.iterate import audit, weekly
from autolit.llm import antigravity
from autolit.llm.quota import QuotaWindow
from autolit.ranking import budget, prefilter

ABSTRACT = "We study how counterfeit consciousness improves retrieval in long documents."


def add(db, number, **fields):
    fields = {"abstract": ABSTRACT, "arxiv_id": f"2612.{number:05d}"} | fields
    paper = Paper(title=f"Paper {number}", authors=[f"Author{number}"], **fields)
    return upsert_paper(db, paper, source="test", external_id=str(number))[0]


def journal(db, number, name, **fields):
    return add(
        db,
        number,
        venue=f"{name} 2026",
        year=2026,
        pub_status=PubStatus.PUBLISHED,
        pub_evidence=f"OpenAlex：{name}",
        **fields,
    )


class Auditor(FakeProvider):
    """依名稱含有的字判斷，並記下每次問了哪些編號。"""

    def __init__(self, papers=None, left=1.0):
        super().__init__(self.answer)
        self.asked, self.papers, self.left = [], papers or {}, left

    def quota(self):
        return [QuotaWindow(name="Gemini 每週", remaining=self.left, stop=0.0)]

    def answer(self, prompt):
        items = json.loads(prompt[prompt.rindex("\n[") :])
        self.asked.append([item["id"] for item in items])
        if "title" in items[0]:
            clear = {"verdict": "clear", "quote": "", "reason_zh": ""}
            return {"papers": [{"id": i["id"]} | self.papers.get(i["id"], clear) for i in items]}
        return {
            "venues": [
                {
                    "id": i["id"],
                    "name": "某刊",
                    "verdict": "predatory" if "Bad" in i["venue"] else "trusted",
                    "reason_zh": "理由",
                }
                for i in items
            ]
        }


@pytest.fixture
def use(monkeypatch):
    def install(model):
        monkeypatch.setattr(audit, "auditor", lambda settings: model)
        return model

    monkeypatch.setattr(sources, "retracted", lambda settings, papers: set())
    return install


def verdicts(db, table="venue_audits"):
    return {r["paper_id"]: r["verdict"] for r in db.all(f"SELECT * FROM {table}")}


def test_each_venue_is_asked_once_and_every_paper_gets_a_result(db, settings, use):
    model = use(Auditor())
    good, same = journal(db, 1, "Good Journal"), journal(db, 2, "Good Journal")
    bad, preprint = journal(db, 3, "Bad Journal"), add(db, 4)
    result = audit.review(db, settings)
    assert (result["judged"], result["flagged"], result["papers"]) == (2, 1, 4)
    assert model.asked[0] == [good, bad]
    assert verdicts(db) == {
        good: "trusted",
        same: "trusted",
        bad: "predatory",
        preprint: "preprint",
    }
    # 預印本也要看內容。
    assert verdicts(db, "paper_audits")[preprint] == "clear"

    # 審過的不重審；同一種來源的新論文直接沿用，只看內容。
    model.asked.clear()
    late = journal(db, 5, "Bad Journal")
    audit.review(db, settings)
    assert model.asked == [[late]] and verdicts(db)[late] == "predatory"
    assert not audit.due(db, settings)


def test_preprint_is_audited_again_once_published(db, settings, use):
    use(Auditor())
    pid = add(db, 1)
    audit.review(db, settings)
    assert journal(db, 1, "Bad Journal") == pid
    audit.review(db, settings)
    assert verdicts(db) == {pid: "predatory"}


def test_predatory_fake_and_retracted_papers_are_never_candidates(db, settings, use, monkeypatch):
    ids = [journal(db, 1, "Bad Journal"), add(db, 2), add(db, 3), add(db, 4), add(db, 5)]
    fake = {"quote": "counterfeit consciousness", "reason_zh": "怪異術語"}
    use(Auditor({ids[1]: fake | {"verdict": "bogus"}, ids[3]: fake | {"verdict": "doubtful"}}))
    monkeypatch.setattr(sources, "retracted", lambda settings, papers: {ids[2]})
    audit.review(db, settings)
    assert excluded_papers(db) == set(ids[:3])
    # 只是有疑點的照常推薦，由網頁標示。
    assert prefilter.candidate_pool(db, settings) == ids[3:]


def test_accusation_needs_a_quote_from_the_paper(db, settings, use):
    pid = add(db, 1)
    lie = {"verdict": "bogus", "quote": "words that are not there", "reason_zh": "x"}
    model = use(Auditor({pid: lie}))
    audit.review(db, settings)
    assert verdicts(db, "paper_audits") == {pid: "unknown"} and len(model.asked) == 2


def test_auditor_is_told_the_date_so_new_model_names_are_not_suspicious(db, settings, use):
    add(db, 1)
    model = use(Auditor())
    audit.review(db, settings)
    assert f"今天是 {datetime.now().date()}" in model.prompts[-1]


def test_old_papers_leave_quota_for_new_ones(db, settings, use):
    new, old = add(db, 1), add(db, 2)
    db.execute("UPDATE papers SET backlog = 1 WHERE id = ?", (old,))
    done_today(db)
    use(Auditor(left=0.0))
    before, audit._PAPERS_BATCH = audit._PAPERS_BATCH, 1
    try:
        audit.review(db, settings)
        assert set(verdicts(db, "paper_audits")) == {new}
        use(Auditor(left=0.01))
        audit.review(db, settings)
    finally:
        audit._PAPERS_BATCH = before
    assert set(verdicts(db, "paper_audits")) == {new, old}


def done_today(db):
    db.execute("INSERT INTO runs (kind, status) VALUES ('daily', 'done')")


@pytest.mark.parametrize(
    "left, days, short, hours, done, count",
    [
        (0.29, 2.6, 1.0, 5, True, 2000),  # 週日晚上重置，先留兩天的每日流程
        (0.03, 2.6, 1.0, 5, True, 0),
        (0.29, 2.6, 1.0, 5, False, 1884),  # 今天的還沒做完，再多留一天
        (0.05, 0.1, 1.0, 1, True, 384),  # 下次流程前就重置，可以全部用完
        (0.9, 6.0, 0.4, 30, True, 25),  # 5 小時額度在下次流程前不會重置，留一次的份
        (0.9, 6.0, 0.4, 1, True, 150),
    ],
)
def test_bulk_work_leaves_quota_for_the_daily_run(
    db, settings, left, days, short, hours, done, count
):
    now = day_start() + timedelta(hours=3)
    if done:
        db.execute(
            "INSERT INTO runs (kind, status, started_at) VALUES ('daily', 'done', ?)",
            (f"{now - timedelta(hours=2):%Y-%m-%dT%H:%M:%SZ}",),
        )
    model = FakeProvider({})
    model.quota = lambda: [
        QuotaWindow(
            name="Gemini 每週", remaining=left, resets_at=now + timedelta(days=days), stop=0.0
        ),
        QuotaWindow(name="Gemini 5 小時", remaining=short, resets_at=now + timedelta(hours=hours)),
    ]
    cost = {"每週": 0.00013, "5 小時": 0.002 if short < 1 else 0.0001}
    assert budget.bulk_limit(db, model, 9999, cost, now) == count


def test_schedule_resumes_after_a_failure_without_hammering(db, settings, use):
    add(db, 1)
    broken = FakeProvider(QuotaExhausted("Gemini 每週額度剩 9%"))
    use(broken)
    weekly.continue_audit(settings)
    assert len(broken.prompts) == 1 and "9%" in audit.progress(db)["error"]
    weekly.continue_audit(settings)
    assert len(broken.prompts) == 1
    use(Auditor())
    assert weekly.continue_audit(settings, now=datetime.now(UTC) + timedelta(hours=1)) == 1
    assert audit.progress(db)["papers_waiting"] == 0 and audit.progress(db)["error"] is None


def test_never_falls_back_to_a_weaker_model(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(antigravity, "find_agy", lambda: tmp_path / "agy")
    listed = "gemini-4-neon-high\tx\ngemini-4-neon-xhigh\tx\n"
    monkeypatch.setattr(antigravity, "run", lambda *a, **k: (0, listed, ""))
    assert audit.auditor(settings).model == "gemini-4-neon"
    monkeypatch.setattr(antigravity, "run", lambda *a, **k: (0, "gemini-4-neon-high\tx\n", ""))
    with pytest.raises(LLMError, match="不改用較低的"):
        audit.auditor(settings)
    monkeypatch.setattr(antigravity, "run", lambda *a, **k: (1, "", "offline"))
    with pytest.raises(LLMError, match="清單"):
        audit.auditor(settings)


def test_effort_below_high_is_refused(settings):
    values = settings.llm.model_dump()
    with pytest.raises(ValueError, match="high"):
        LLM(**values | {"effort": {"audit": "medium"}})
    assert llm.PROVIDERS[settings.llm.auditor.split("/")[0]]


def test_papers_of_one_conference_share_a_group(db):
    for number, year in ((1, 2025), (2, 2026)):
        journal(db, number, "ACL", acl_id=f"{year}.acl-long.{number}", doi=f"10.18653/v1/{number}")
        db.execute(
            "UPDATE papers SET venue = ?, pub_evidence = ? WHERE id = ?",
            (f"ACL {year}", f"ACL Anthology：{year}.acl-long.{number}", number),
        )
    assert [len(papers) for papers in audit.pending(db).values()] == [2]
