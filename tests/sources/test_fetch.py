"""來源模組的離線測試。固定資料都是虛構的，不含真實名單。"""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import httpx
import pytest

from autolit import sources
from autolit.core import PubStatus
from autolit.sources import acl, arxiv, paperlists
from autolit.sources.base import TopicFilter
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
    sources.fetch(db, small, sources=["arxiv"])
    expected = f"{last - timedelta(days=3):%Y%m%d}0000"
    assert expected in calls[-1].url.params["search_query"]


def test_arxiv_incomplete_pages_fail(tmp_path, web):
    routes, _ = web
    routes["export.arxiv.org"] = lambda r: (
        feed(entry(), total=5) if r.url.params["start"] == "0" else feed(total=5)
    )
    with Http(tmp_path) as http, pytest.raises(SourceError, match="不完整"):
        arxiv.search(http, "q")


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
    batch = acl.parse_collection(ACL_XML, TopicFilter(settings.topics))
    [record] = batch.records
    assert record.paper.title == "A RAG Paper"
    assert record.paper.published_at == date(2026, 7, 1)
    assert record.paper.pdf_url == "https://aclanthology.org/2026.acl-long.1.pdf"
    assert batch.skipped == {"不符合主題詞": 1, "已撤回": 1}


def test_paperlists_only_accepted(settings):
    batch = paperlists.parse_list(
        json.dumps(ROWS).encode(), "icml2026", TopicFilter(settings.topics)
    )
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
        ("Agent memories", False),
        ("Dense retrieval", True),
        ("DRAG force on fragments", False),
        ("a rag doll", False),
    ],
)
def test_topic_filter(settings, text, expected):
    assert TopicFilter(settings.topics)(text) is expected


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
