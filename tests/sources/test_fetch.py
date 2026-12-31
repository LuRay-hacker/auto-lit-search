"""來源模組的離線測試。固定資料都是虛構的，不含真實名單。"""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import httpx
import pytest

from autolit import sources
from autolit.core import Paper, PubStatus, withdrawn_papers
from autolit.iterate import status
from autolit.sources import acl, arxiv, paperlists
from autolit.sources.base import Batch, Context, Record, TopicFilter, editions
from autolit.sources.http import Http, NotFound, SourceError

CORE = ["arxiv", "acl", "paperlists"]


def feed(*entries: str, total: int | None = None) -> bytes:
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom" '
        'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
        f"<o:totalResults>{len(entries) if total is None else total}</o:totalResults>"
        + "".join(entries)
        + "</feed>"
    ).encode()


def entry(number: str = "2612.00001", title: str = "A RAG Paper", extra: str = "") -> str:
    return (
        f"<entry><id>http://arxiv.org/abs/{number}v2</id><title>{title}</title>"
        "<updated>2026-12-21T00:00:00Z</updated><published>2026-12-20T00:00:00Z</published>"
        "<summary>We study\n retrieval.</summary><author><name>Ann Lee</name></author>"
        f'<category term="cs.CL"/>{extra}</entry>'
    )


ACL_XML = b"""<collection id="2026.acl">
<volume id="long"><meta><month>July</month><year>2026</year></meta>
<paper id="0" type="frontmatter"><title>Front Matter</title></paper>
<paper id="1"><title><fixed-case>A</fixed-case> <fixed-case>RAG</fixed-case> Paper</title>
<author><first>Ann</first><last>Lee</last></author><abstract>We study retrieval.</abstract>
<pdf hash="x"/><doi>10.18653/v1/2026.acl-long.1</doi></paper>
<paper id="2"><title>Parsing Trees</title><abstract>No match.</abstract></paper>
<paper id="3"><title>Old RAG</title><retracted date="2026-08-01">x</retracted></paper>
</volume><volume id="tutorials"><meta><year>2026</year></meta>
<paper id="1"><title>RAG Tutorial</title></paper></volume></collection>"""

ROWS = [
    {"title": "Accepted RAG", "status": "Poster", "track": "main", "author": "Bo Chen;Cy Wu",
     "abstract": "Text.", "openreview_forum": "aaa"},
    {"title": "Rejected RAG", "status": "Reject", "track": "main", "author": "D", "abstract": "T"},
    {"title": "Withdrawn RAG", "status": "Withdraw", "track": "main", "author": "D"},
    {"title": "Unknown RAG", "status": "", "track": "main", "author": "D"},
    {"title": "Workshop RAG", "status": "Poster", "track": "workshop_x", "author": "D"},
    {"title": "Image Models", "status": "Oral", "track": "main", "author": "D", "abstract": "T"},
]  # fmt: skip


@pytest.fixture
def web(monkeypatch):
    """攔截所有連線。測試把網址片段對應到回應。"""
    routes: dict[str, object] = {}
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        for part, reply in routes.items():
            if part in str(request.url):
                reply = reply(request) if callable(reply) else reply
                return (
                    reply
                    if isinstance(reply, httpx.Response)
                    else httpx.Response(200, content=reply)
                )
        return httpx.Response(404)

    original = Http.__init__

    def init(self, cache_dir, **_):
        original(self, cache_dir, transport=httpx.MockTransport(handler), sleep=lambda _: None)

    monkeypatch.setattr(Http, "__init__", init)
    return routes, calls


@pytest.fixture
def small(settings):
    settings.sources.acl_events = ["acl-2026"]
    settings.sources.paperlists = ["icml2026"]
    return settings


def test_fetch_merges_and_is_repeatable(db, small, web):
    routes, _ = web
    routes["export.arxiv.org"] = feed(entry())
    routes["2026.acl.xml"] = ACL_XML
    routes["icml2026.json"] = json.dumps(ROWS).encode()

    first = sources.fetch(db, small, sources=CORE)
    assert first.errors == {}
    assert first.by_source == {"arxiv": 1, "acl:acl-2026": 1, "paperlists:icml2026": 1}
    # 預印本與會議版合併成一筆，並升為已發表。
    assert (first.inserted, first.updated) == (2, 1)
    row = db.one("SELECT * FROM papers WHERE arxiv_id = '2612.00001'")
    assert row["acl_id"] == "2026.acl-long.1"
    assert (row["pub_status"], row["venue"]) == ("published", "ACL 2026")

    again = sources.fetch(db, small, sources=CORE)
    assert (again.inserted, again.updated) == (0, 0)
    assert db.one("SELECT count(*) FROM papers")[0] == 2


def test_one_failing_source_does_not_stop_others(db, small, web):
    routes, _ = web
    routes["export.arxiv.org"] = lambda _: httpx.Response(503)
    routes["2026.acl.xml"] = ACL_XML
    report = sources.fetch(db, small, sources=CORE)
    assert set(report.errors) == {"arxiv", "paperlists:icml2026"}
    assert report.by_source == {"acl:acl-2026": 1}


def test_source_selection(db, small, web):
    routes, _ = web
    routes["2026.acl.xml"] = ACL_XML
    report = sources.fetch(db, small, sources=["acl", "nope"])
    assert list(report.by_source) == ["acl:acl-2026"]
    assert "nope" in report.errors


def test_since_continues_from_last_success(db, small, web):
    routes, calls = web
    routes["export.arxiv.org"] = feed()
    sources.fetch(db, small, sources=["arxiv"])
    state = small.data_dir / "cache" / "fetch_state.json"
    last = date.today() - timedelta(days=30)
    state.write_text(json.dumps({"arxiv": last.isoformat()}), encoding="utf-8")
    calls.clear()
    sources.fetch(db, small, sources=["arxiv"])
    expected = f"{last - timedelta(days=3):%Y%m%d}0000"
    assert expected in calls[0].url.params["search_query"]


def test_arxiv_incomplete_pages_fail(tmp_path, web):
    routes, _ = web
    routes["export.arxiv.org"] = lambda r: (
        feed(entry(), total=5) if r.url.params["start"] == "0" else feed(total=5)
    )
    with Http(tmp_path) as http, pytest.raises(SourceError, match="不完整"):
        arxiv.search(http, "q")


def test_weekly_list_continues_from_the_missing_page(settings, web):
    """翻頁途中被限制連線時，下次只抓還沒抓到的頁。"""
    routes, _ = web
    asked, blocked = [], True

    def reply(request):
        start = request.url.params["start"]
        asked.append(start)
        if start == "1" and blocked:
            return httpx.Response(429)
        return httpx.Response(200, content=feed(entry(f"2612.0000{int(start) + 1}"), total=2))

    routes["export.arxiv.org"] = reply
    days = date(2026, 12, 20), date(2026, 12, 26)
    with pytest.raises(SourceError):
        sources.submitted(settings, *days)
    assert asked.count("0") == 1
    asked.clear()
    blocked = False
    found = sources.submitted(settings, *days)
    assert [r.external_id for r in found] == ["2612.00001", "2612.00002"] and asked == ["1"]


def test_weekly_list_never_remembers_an_empty_answer(settings, web):
    routes, _ = web
    days = date(2026, 12, 20), date(2026, 12, 26)
    routes["export.arxiv.org"] = feed()
    with pytest.raises(SourceError, match="沒有回傳"):
        sources.submitted(settings, *days)
    routes["export.arxiv.org"] = feed(entry(), entry("2612.00002"))
    assert len(sources.submitted(settings, *days)) == 2


def test_arxiv_record():
    comment = "<arxiv:comment>Accepted at SIGIR 2026. https://github.com/a/b.</arxiv:comment>"
    _, [record], _ = arxiv.parse_feed(feed(entry(extra=comment)))
    paper = record.paper
    assert (paper.arxiv_id, paper.abstract) == ("2612.00001", "We study retrieval.")
    assert (paper.pub_status, paper.venue) == (PubStatus.CLAIMED, "SIGIR 2026")
    assert paper.code_url == "https://github.com/a/b"


@pytest.mark.parametrize(
    ("comment", "journal", "status", "venue"),
    [
        ("19 pages, 4 figures", None, "preprint", None),
        ("Submitted to ICML 2026", None, "preprint", None),
        ("Under review at ACL", None, "preprint", None),
        ("Accepted to the RAG Workshop at NeurIPS 2026", None, "claimed", "NeurIPS 2026 Workshop"),
        ("To appear in ACL'26", None, "claimed", "ACL 2026"),
        (None, "Some Journal 12 (2026)", "claimed", "Some Journal 12 (2026)"),
        (None, "A. Author. " * 12, "claimed", None),
    ],
)
def test_publication_claim(comment, journal, status, venue):
    assert arxiv.publication_claim(comment, journal)[:2] == (status, venue)


def test_acl_parse(settings):
    batch = acl.parse_collection(ACL_XML, TopicFilter(settings))
    [record] = batch.records
    assert record.paper.title == "A RAG Paper"
    assert record.paper.published_at == date(2026, 7, 1)
    assert record.paper.pdf_url == "https://aclanthology.org/2026.acl-long.1.pdf"
    assert batch.skipped == {"不符合主題詞": 1, "已撤回": 1}


def test_paperlists_only_accepted(settings):
    batch = paperlists.parse_list(json.dumps(ROWS).encode(), "icml2026", TopicFilter(settings))
    assert [r.paper.title for r in batch.records] == ["Accepted RAG"]
    assert batch.records[0].external_id == "icml2026:aaa"
    assert batch.skipped == {"未錄取或狀態不明": 3, "非主會議": 1, "不符合主題詞": 1}


def test_paperlists_large_file_is_verified(db, small, web):
    routes, _ = web
    body = json.dumps(ROWS).encode()
    digest = hashlib.sha256(body).hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize 1\n"
    routes["raw.githubusercontent.com"] = pointer.encode()
    routes["/raw/main/"] = pointer.encode()
    routes["/resolve/main/"] = b"[]"
    report = sources.fetch(db, small, sources=["paperlists"])
    assert "不完整" in report.errors["paperlists:icml2026"]
    routes["/resolve/main/"] = body
    assert sources.fetch(db, small, sources=["paperlists"]).inserted == 1


def test_paperlists_missing_details_come_from_arxiv(db, small, web):
    routes, _ = web
    row = {"title": "A RAG Paper", "status": "Accept", "track": "main", "id": "x"}
    routes["icml2026.json"] = json.dumps([row]).encode()
    routes["export.arxiv.org"] = feed(entry(), entry("2612.00002", "A RAG Paper Extended"))
    sources.fetch(db, small, sources=["paperlists"])
    [paper] = db.all("SELECT * FROM papers")
    assert (paper["arxiv_id"], paper["abstract"]) == ("2612.00001", "We study retrieval.")
    assert paper["pub_status"] == "published"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Retrieval-Augmented Generation", True),
        ("retrieval augmented LMs", True),
        ("LightRAG and RAGs", True),
        ("GraphRAG", True),
        ("Agent memories", True),
        ("Memory-efficient serving of LLM agents", False),
        ("GPU memory allocation", False),
        ("Childhood memories", False),
        ("Training a search agent", True),
        ("A passage reranker", True),
        ("Re-ranking products", False),
        ("Image retrieval with LLMs", False),
        ("Dense retrieval", True),
        ("DRAG force on fragments", False),
        ("a rag doll", False),
    ],
)
def test_topic_filter(settings, text, expected):
    assert TopicFilter(settings)(text) is expected


def test_combined_rules_look_at_title_and_abstract(settings):
    on_topic = TopicFilter(settings)
    assert on_topic("Consolidating Memory", "We study LLM agents.")
    # 只在摘要順帶提到 memory 的不收。
    assert not on_topic("Consolidation", "LLM agents run out of memory.")
    settings.sources.match_phrases = settings.sources.match_combined = []
    assert not TopicFilter(settings)("Consolidating Memory", "We study LLM agents.")


def test_arxiv_filters_locally_and_splits_long_ranges(db, small, web):
    routes, calls = web
    routes["export.arxiv.org"] = feed(entry(), entry("2612.00002", "Protein Folding"))
    since = date.today() - timedelta(days=13)
    report = sources.fetch(db, small, sources=["arxiv"], since=since)
    assert (report.inserted, report.skipped) == (1, 1)
    queries = [c.url.params["search_query"] for c in calls]
    assert len(queries) == 2 and "ti:" not in queries[0]
    assert f"{since:%Y%m%d}0000 TO {since + timedelta(days=6):%Y%m%d}2359" in queries[0]
    assert f"{since + timedelta(days=7):%Y%m%d}0000 TO {date.today():%Y%m%d}2359" in queries[1]
    # 整個分類的資料很大，不留在快取。
    assert not list((small.data_dir / "cache" / "http").glob("*.bin"))


@pytest.mark.parametrize(
    ("today", "years"),
    [
        (date(2026, 10, 31), [2026, 2025]),
        (date(2026, 12, 28), [2026, 2025, 2027]),
        (date(2027, 1, 5), [2027, 2026]),
        (date(2027, 6, 15), [2027, 2026]),
    ],
)
def test_conference_years_follow_the_date(settings, today, years):
    context = Context(settings, None, lambda _: today, today)
    names = settings.sources.acl_events
    assert {"acl", "emnlp", "naacl"} <= set(names)
    assert set(acl.jobs(context)) == {f"acl:{n}-{y}" for n in names for y in years}
    lists = settings.sources.paperlists
    assert set(paperlists.jobs(context)) == {f"paperlists:{n}{y}" for n in lists for y in years}


def test_year_can_still_be_fixed():
    assert editions(["acl-2024", "cl"], date(2027, 6, 1), "-") == ["acl-2024", "cl-2027", "cl-2026"]


def test_unpublished_list_is_checked_again_next_week_only(db, small, web):
    routes, _ = web
    report = sources.fetch(db, small, sources=["acl", "paperlists"])
    assert set(report.errors) == {"acl:acl-2026", "paperlists:icml2026"}
    assert not status.incomplete(small, report.errors)
    # 曾經抓到的名單突然消失才算失敗。
    routes["2026.acl.xml"] = ACL_XML
    sources.fetch(db, small, sources=["acl"])
    routes.clear()
    for cached in (small.data_dir / "cache" / "http").iterdir():
        cached.unlink()
    assert status.incomplete(small, sources.fetch(db, small, sources=["acl"]).errors)


def test_large_file_not_synced_yet_is_a_failure(db, small, web):
    routes, _ = web
    routes["raw.githubusercontent.com"] = b"version https://git-lfs.github.com/spec/v1\n"
    report = sources.fetch(db, small, sources=["paperlists"])
    assert status.incomplete(small, report.errors)


def test_paper_withdrawn_later_is_labelled(db, small, web):
    """推薦後才撤回的論文，每天補資料時會發現。"""
    routes, _ = web
    routes["export.arxiv.org"] = feed(entry())
    sources.fetch(db, small, sources=["arxiv"])
    assert withdrawn_papers(db) == set()
    run = db.execute("INSERT INTO runs (kind) VALUES ('recommend')").lastrowid
    db.execute(
        "INSERT INTO recommendations (run_id, paper_id, position, slot, reason_zh) "
        "VALUES (?, 1, 1, 'ranked', 'x')",
        (run,),
    )
    note = "<arxiv:comment>This paper has been withdrawn by the authors</arxiv:comment>"
    routes["export.arxiv.org"] = feed(entry(extra=note))
    sources.recheck_withdrawn(db, small)
    assert withdrawn_papers(db) == {1}
    # 之後有正式發表的版本，就不再視為撤回。
    db.execute("UPDATE papers SET pub_status = 'published'")
    assert withdrawn_papers(db) == set()


def test_http_cache_etag_and_retry(tmp_path, web):
    routes, calls = web
    replies = [
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(200, content=b"v1", headers={"ETag": '"1"'}),
        httpx.Response(304),
    ]
    routes["example.org"] = lambda _: replies.pop(0)
    with Http(tmp_path) as http:
        url = "https://example.org/a"
        assert http.get(url) == b"v1"
        assert http.get(url) == b"v1"
        assert len(calls) == 2
        assert http.get(url, max_age=timedelta(0)) == b"v1"
        assert calls[-1].headers["if-none-match"] == '"1"'


def test_http_errors_hide_secrets(tmp_path, web):
    routes, _ = web
    routes["example.org"] = lambda _: httpx.Response(429, headers={"Retry-After": "9999"})
    with Http(tmp_path) as http:
        with pytest.raises(SourceError) as error:
            http.get("https://example.org/a", secret_params={"api_key": "s3cret"})
        assert "s3cret" not in str(error.value)
        with pytest.raises(NotFound):
            http.get("https://missing.org/a")
    assert not any(b"s3cret" in p.read_bytes() for p in tmp_path.iterdir())


def test_unreachable_host_is_paused_instead_of_retried_for_hours(tmp_path, monkeypatch):
    from autolit.sources import http as module

    sent, online = [], []

    def reply(request):
        sent.append(request.url.host)
        return httpx.Response(200 if online else 429, content=b"ok")

    def ask(path):
        # 每次都新開連線，像逐篇取全文時一樣。
        with Http(tmp_path, transport=httpx.MockTransport(reply), sleep=lambda _: None) as client:
            return client.get(f"https://a.test/{path}")

    for i in range(10):
        with pytest.raises(SourceError):
            ask(i)
    assert len(sent) == 2 * module._MAX_TRIES
    # 暫停結束後只試一次；成功就恢復正常。
    later = module.time.monotonic() + module._PAUSE_SECONDS + 1
    monkeypatch.setattr(module.time, "monotonic", lambda: later)
    with pytest.raises(SourceError):
        ask("x")
    assert len(sent) == 2 * module._MAX_TRIES + 1
    module._failures["a.test"] = (3, 0.0)
    online.append(True)
    assert ask("y") == b"ok" and "a.test" not in module._failures


def listing(i, venue="ICLR 2027", day=None):
    paper = Paper(
        title=f"Paper {venue} {i}",
        authors=[f"A{i}"],
        abstract="a",
        venue=venue,
        year=int(venue.split()[1]),
        pub_status=PubStatus.PUBLISHED,
        published_at=day,
    )
    return Record(paper, f"{venue}-{i}")


@pytest.fixture
def lists(monkeypatch):
    """可以控制內容的會議來源。值是 None 代表名單還沒公開。"""
    found = {}

    def job(name):
        if found[name] is None:
            raise NotFound("沒有這份資料（404）")
        return Batch(records=list(found[name]))

    def jobs(source):
        return lambda ctx: {
            name: (lambda name=name: job(name)) for name in found if name.startswith(source)
        }

    names = ("paperlists", "acl", "openalex")
    monkeypatch.setattr(sources, "SOURCES", {name: jobs(name) for name in names})
    return found


def zones(db):
    return [row[0] for row in db.all("SELECT backlog FROM papers ORDER BY id")]


def test_only_lists_seen_as_unpublished_count_as_announced(db, settings, lists):
    lists["paperlists:iclr2027"] = None
    lists["paperlists:iclr2025"] = [listing(1, "ICLR 2025")]
    sources.fetch(db, settings)
    assert zones(db) == [1]
    lists["paperlists:iclr2027"] = [listing(1)]
    sources.fetch(db, settings)
    lists["paperlists:iclr2027"] += [listing(2)]  # 隔幾天補齊
    db.execute("UPDATE list_checks SET released_at = datetime(released_at, '-10 days')")
    sources.fetch(db, settings)
    assert zones(db) == [1, 0, 0]
    lists["paperlists:iclr2027"] += [listing(3)]  # 兩週後才擴充主題補抓
    db.execute("UPDATE list_checks SET released_at = datetime(released_at, '-10 days')")
    sources.fetch(db, settings)
    assert zones(db) == [1, 0, 0, 1]


def test_backfilled_conferences_are_old(db, settings, lists):
    today = date.today()
    lists["openalex"] = [
        listing(1, "WSDM 2025", date(today.year - 1, 2, 1)),
        listing(1, "ECIR 2026", today - timedelta(days=200)),
        listing(1, "WWW 2026", today - timedelta(days=5)),
    ]
    sources.fetch(db, settings)
    assert zones(db) == [1, 1, 0]


def test_conference_already_known_from_another_source_is_old(db, settings, lists):
    lists["openalex"] = [
        listing(i, "EMNLP 2026", date.today() - timedelta(days=60)) for i in range(12)
    ]
    lists["acl:emnlp-2026"] = None
    sources.fetch(db, settings)
    db.execute("UPDATE papers SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-20 days')")
    lists["acl:emnlp-2026"] = [listing(50, "EMNLP 2026")]
    sources.fetch(db, settings)
    assert zones(db) == [1] * 13


def test_journals_keep_adding_new_papers(db, settings, lists):
    lists["acl:tacl-2026"] = [listing(1, "TACL 2026")]
    sources.fetch(db, settings)
    lists["acl:tacl-2026"] += [listing(2, "TACL 2026")]
    sources.fetch(db, settings)
    assert zones(db) == [1, 0]


def test_acceptance_after_a_submission_list_counts_as_announced(db, settings, lists, monkeypatch):
    def rows(status):
        return [
            {
                "title": f"Retrieval-Augmented Generation {i}",
                "abstract": "RAG",
                "author": f"A{i}",
                "status": status,
                "id": str(i),
            }
            for i in range(3)
        ]

    def fetch(status):
        body = json.dumps(rows(status)).encode()
        batch = paperlists.parse_list(body, "iclr2027", TopicFilter(settings))
        monkeypatch.setattr(
            sources, "SOURCES", {"paperlists": lambda ctx: {"paperlists:iclr2027": lambda: batch}}
        )
        sources.fetch(db, settings)
        return batch.undecided

    assert fetch("Active") and zones(db) == []
    assert not fetch("Poster") and zones(db) == [0, 0, 0]


def test_request_interval_is_shared_between_connections(tmp_path):
    waits: list[float] = []
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x"))
    for number in range(2):
        with Http(tmp_path, transport=transport, sleep=waits.append) as http:
            http.get("https://api.crossref.org/works", {"n": str(number)})
    # 每次連線都新開一個 Http，仍要間隔一秒以上。
    assert waits and 1.0 < waits[-1] <= 1.1
