"""OpenAlex、JMLR 與全文的離線測試。固定資料都是虛構的。"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta

import httpx
import pytest

from autolit import sources
from autolit.core import Paper, PubStatus, get_paper, upsert_paper
from autolit.sources import ecir, fulltext, jmlr, manual, openalex
from autolit.sources.base import TopicFilter
from autolit.sources.http import Http, SourceError

SIGIR = {
    "id": "https://openalex.org/S4363608773",
    "display_name": "SIGIR Conference",
    "type": "conference",
}
ARXIV = {"id": "https://openalex.org/S1", "display_name": "arXiv", "type": "repository"}


def work(number: int = 1, title: str = "A RAG Paper", source: dict | None = SIGIR, **extra) -> dict:
    location = {
        "source": source,
        "version": "publishedVersion",
        "is_oa": True,
        "pdf_url": None,
        "landing_page_url": "https://doi.org/10.1/a",
    }
    return {
        "id": f"https://openalex.org/W{number}",
        "title": title,
        "type": "conference-paper",
        "doi": f"https://doi.org/10.1/{number}",
        "ids": {},
        "publication_year": 2026,
        "publication_date": "2026-07-20",
        "primary_location": location,
        "best_oa_location": None,
        "locations": [location],
        "authorships": [{"author": {"display_name": "Ann Lee"}}],
        "cited_by_count": 7,
        "is_retracted": False,
        "abstract_inverted_index": {"study": [1], "We": [0], "retrieval.": [2]},
        **extra,
    }


def reply(*works: dict, total: int | None = None) -> bytes:
    meta = {"count": len(works) if total is None else total}
    return json.dumps({"results": works, "meta": meta}).encode()


def pdf(text: str) -> bytes:
    stream = f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET"
    return (
        "%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        "2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        "3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 9000 800]/Contents 4 0 R"
        "/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        f"4 0 obj<</Length {len(stream)}>>stream\n{stream}\nendstream endobj\n"
        "5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        "trailer<</Root 1 0 R>>\n%%EOF"
    ).encode()


LONG = "Retrieval helps language models. " * 30


@pytest.fixture
def web(monkeypatch):
    routes: dict[str, object] = {}
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        for part, answer in routes.items():
            if part in str(request.url):
                answer = answer(request) if callable(answer) else answer
                if isinstance(answer, httpx.Response):
                    return answer
                return httpx.Response(200, content=answer)
        return httpx.Response(404)

    original = Http.__init__

    def init(self, cache_dir, **_):
        original(self, cache_dir, transport=httpx.MockTransport(handler), sleep=lambda _: None)

    monkeypatch.setattr(Http, "__init__", init)
    return routes, calls


def add(db, **fields) -> int:
    values = {"title": "A RAG Paper", "authors": ["Ann Lee"], **fields}
    return upsert_paper(db, Paper(**values), source="test", external_id=values["title"])[0]


def test_openalex_fetch(db, settings, web):
    routes, _ = web
    routes["api.openalex.org"] = reply(
        work(1),
        work(2, "RAG Withdrawn", is_retracted=True),
        work(3, "RAG Editorial", type="editorial"),
        work(4, "Rag Dolls", abstract_inverted_index=None),
    )
    report = sources.fetch(db, settings, sources=["openalex"])
    assert (report.inserted, report.skipped, report.errors) == (1, 3, {})
    row = db.one("SELECT * FROM papers")
    assert (row["venue"], row["pub_status"], row["citations"]) == ("SIGIR 2026", "published", 7)
    assert row["abstract"] == "We study retrieval."


def test_openalex_incomplete_pages_fail(db, settings, web):
    routes, _ = web
    routes["api.openalex.org"] = lambda r: (
        reply(work(), total=5) if r.url.params["page"] == "1" else reply(total=5)
    )
    report = sources.fetch(db, settings, sources=["openalex"])
    assert "不完整" in report.errors["openalex"]
    assert db.one("SELECT count(*) FROM papers")[0] == 0


def test_enrich_by_arxiv_id_upgrades_status(db, settings, web):
    routes, _ = web
    paper_id = add(db, arxiv_id="2601.00001")
    routes["api.openalex.org"] = reply(work(doi="https://doi.org/10.48550/arxiv.2601.00001"))
    assert sources.enrich(db, settings, [paper_id]) == 1
    paper = get_paper(db, paper_id)
    assert (paper.pub_status, paper.venue) == (PubStatus.PUBLISHED, "SIGIR 2026")
    assert paper.citations == 7
    assert sources.enrich(db, settings, [paper_id]) == 0


def test_enrich_by_title_needs_same_author(db, settings, web):
    routes, _ = web
    mine = add(db)
    other = add(db, title="Another RAG Paper", authors=["Bo Chen"])
    routes["api.openalex.org"] = reply(work(1), work(2, "Another RAG Paper"))
    assert sources.enrich(db, settings, [mine, other]) == 1
    assert get_paper(db, mine).openalex_id == "W1"
    assert get_paper(db, other).openalex_id is None
    assert db.one("SELECT count(*) FROM papers")[0] == 2


def test_enrich_merges_when_ids_reveal_a_duplicate(db, settings, web):
    routes, _ = web
    first = add(db)
    second = add(db, title="A RAG Paper (Extended)", doi="10.1/1")
    routes["api.openalex.org"] = lambda r: (
        reply() if r.url.params["filter"].startswith("doi:") else reply(work(1))
    )
    sources.enrich(db, settings, [first, second])
    assert db.one("SELECT count(*) FROM papers")[0] == 1
    assert get_paper(db, first).doi == "10.1/1"


def test_repository_is_not_a_publication():
    assert openalex.publication(work(source=ARXIV)) is None
    corr = {"id": "https://openalex.org/S2", "display_name": "CoRR", "type": "journal"}
    assert openalex.publication(work(source=corr)) is None
    assert openalex.publication(work(source=None)) is None


def test_jmlr_volume(settings):
    page = b"""<dl><dt>A Theory of RAG</dt><dd><b><i>Ann Lee, Bo Chen</i></b>; (1):1, 2026.
    [<a href='/papers/v27/1.html'>abs</a>][<a href='/papers/volume27/1/1.pdf'>pdf</a>]</dl>
    <dl><dt>Other</dt><dd><i>C</i>[<a href='/papers/v27/2.html'>abs</a>]</dl>"""
    batch = jmlr.parse_volume(page, 2026, TopicFilter(settings))
    [record] = batch.records
    assert record.paper.authors == ["Ann Lee", "Bo Chen"]
    assert record.paper.pdf_url == "https://www.jmlr.org/papers/volume27/1/1.pdf"
    assert (record.external_id, record.paper.venue) == ("v27/1.html", "JMLR 2026")
    with pytest.raises(SourceError):
        jmlr.parse_volume(b"<html></html>", 2026, TopicFilter(settings))


def test_fulltext_is_read_once(db, settings, web):
    routes, calls = web
    paper_id = add(db, arxiv_id="2601.00001")
    routes["export.arxiv.org/pdf"] = pdf(LONG)
    assert "Retrieval helps language models." in sources.get_fulltext(db, settings, paper_id)
    sources.get_fulltext(db, settings, paper_id)
    assert len(calls) == 1
    # 原檔永久保存，用論文標題當檔名。
    kept = list((settings.data_dir / "papers").iterdir())
    assert [p.suffix for p in kept] == [".pdf"] and kept[0].read_bytes() == pdf(LONG)


def test_fulltext_skips_blocked_sites_and_finds_open_copy(db, settings, web):
    routes, calls = web
    paper_id = add(db, pdf_url="https://openreview.net/pdf?id=x")
    found = work()
    found["best_oa_location"] = {"is_oa": True, "pdf_url": "https://open.example/a.pdf"}
    routes["api.openalex.org"] = reply(found)
    routes["open.example"] = pdf(LONG)
    assert sources.get_fulltext(db, settings, paper_id)
    assert not any("openreview" in str(c.url) for c in calls)


def test_fulltext_none_or_error(db, settings, web):
    routes, _ = web
    routes["api.openalex.org"] = reply()
    routes["export.arxiv.org/api"] = EMPTY_FEED
    paid = add(db, pdf_url="https://paid.example/a.pdf")
    routes["paid.example"] = lambda _: httpx.Response(403)
    assert sources.get_fulltext(db, settings, paid) is None
    page = add(db, title="Landing RAG", pdf_url="https://page.example/a")
    routes["page.example"] = b"<html>login</html>"
    assert sources.get_fulltext(db, settings, page) is None
    busy = add(db, title="Busy RAG", arxiv_id="2601.00009")
    routes["export.arxiv.org"] = lambda _: httpx.Response(503)
    with pytest.raises(SourceError):
        sources.get_fulltext(db, settings, busy)


EMPTY_FEED = (
    b'<feed xmlns="http://www.w3.org/2005/Atom" '
    b'xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><o:totalResults>0</o:totalResults></feed>'
)


def feed(title: str, author: str) -> bytes:
    entry = (
        "<entry><id>http://arxiv.org/abs/2601.00007v1</id><published>2026-01-02T00:00:00Z"
        f"</published><title>{title}</title><summary>We study it.</summary>"
        f"<author><name>{author}</name></author></entry></feed>"
    )
    return EMPTY_FEED.replace(b">0<", b">1<").replace(b"</feed>", entry.encode())


def test_fulltext_from_official_proceedings(db, settings, web):
    routes, calls = web
    routes["api.openalex.org"] = reply()
    routes["mlr.press/v306/"] = (
        b'<p class="title">Other</p>[<a href="https://x.example/o.pdf">PDF</a>]'
        b'<p class="title">Q&amp;A RAG</p>[<a href="https://raw.example/icml.pdf">PDF</a>]'
    )
    routes["mlr.press"] = (
        b'<li><a href="v292"><b>Volume 292</b></a> TerraBytes at ICML 2026</li>'
        b'<li><a href="v306"><b>Volume 306</b></a> Proceedings of ICML 2026</li>'
    )
    link = '<a title="paper title" href="/paper_files/paper/{}/hash/ab-Abstract-{}.html">{}</a>'
    routes["2025/vol38-main"] = link.format(2025, "Conference", "Neural RAG").encode()
    routes["neurips.cc/paper_files/paper/2025/file/ab-Paper-Conference.pdf"] = pdf(LONG)
    routes["neurips.cc/paper_files/paper/2025"] = (
        b'<a href="/paper_files/paper/2025/vol38-main">Main</a>'
        + link.format(2025, "Creative", "Art").encode()
    )
    routes["raw.example/icml.pdf"] = pdf(LONG)
    blocked = "https://openreview.net/pdf?id="
    icml = add(db, title="Q&A RAG", venue="ICML 2026", pdf_url=blocked + "a")
    nips = add(db, title="Neural RAG", venue="NeurIPS 2025", pdf_url=blocked + "b")
    assert sources.get_fulltext(db, settings, icml)
    assert sources.get_fulltext(db, settings, nips)
    assert not any("openreview" in str(c.url) for c in calls)


def test_fulltext_falls_back_to_same_title_on_arxiv(db, settings, web):
    routes, calls = web
    # 論文集尚未出版（404）；ACM 禁止程式下載，不能連線。
    paper_id = add(db, venue="NeurIPS 2026", pdf_url="https://dl.acm.org/doi/pdf/10.1/1")
    routes["api.openalex.org"] = reply()
    routes["export.arxiv.org/pdf/2601.00007"] = pdf(LONG)
    routes["export.arxiv.org/api"] = feed("A RAG Paper", "Bo Chen")
    assert sources.get_fulltext(db, settings, paper_id) is None
    mine = add(db, title="My RAG Paper", venue="NeurIPS 2026")
    routes["export.arxiv.org/api"] = feed("My RAG Paper", "Ann Lee")
    assert sources.get_fulltext(db, settings, mine)
    assert not any("dl.acm.org" in str(c.url) for c in calls)


def test_fulltext_tries_other_ways_before_reporting_failure(db, settings, web):
    routes, _ = web
    paper_id = add(db)
    routes["api.openalex.org"] = lambda _: httpx.Response(503)
    routes["export.arxiv.org/api"] = EMPTY_FEED
    with pytest.raises(SourceError):
        sources.get_fulltext(db, settings, paper_id)
    other = add(db, title="My RAG Paper")
    routes["export.arxiv.org/api"] = feed("My RAG Paper", "Ann Lee")
    routes["export.arxiv.org/pdf"] = pdf(LONG)
    assert sources.get_fulltext(db, settings, other)


def test_clean_joins_hyphenated_words():
    text = fulltext.clean("retrie\ufffe\nval works\x00" + LONG)
    assert text.startswith("retrieval works")
    assert fulltext.clean("too short") is None


def test_eccv_from_crossref(db, settings, web):
    routes, _ = web

    def item(doi: str, title: str, book: str) -> dict:
        author = [{"given": "Ann", "family": "Lee"}]
        published = {"date-parts": [[2026, 9, 8]]}
        return {
            "DOI": doi, "title": [title], "author": author, "published": published,
            "container-title": ["Lecture Notes in Computer Science", book],
        }  # fmt: skip

    items = [
        item("10.1007/a", "MG$$^2$$-RAG: Graphs", "Computer Vision – ECCV 2026"),
        item("10.1007/b", "Image Models", "Computer Vision – ECCV 2026"),
        item("10.1007/c", "RAG for Vision", "Computer Vision – ECCV 2026 Workshops"),
        item("10.1007/d", "RAG Elsewhere", "Another Book"),
    ]
    routes["api.crossref.org"] = json.dumps({"message": {"items": items}}).encode()
    routes["export.arxiv.org"] = (
        b'<feed xmlns="http://www.w3.org/2005/Atom" '
        b'xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><o:totalResults>0</o:totalResults></feed>'
    )
    report = sources.fetch(db, settings, sources=["eccv"])
    assert report.errors == {}
    [row] = db.all("SELECT * FROM papers")
    assert (row["title"], row["venue"]) == ("MG2-RAG: Graphs", "ECCV 2026")
    assert row["published_at"] == "2026-09-08"


def put_pdf(settings, name: str, text: str) -> None:
    folder = settings.data_dir / "pdf"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(pdf(text) if text else b"broken")


def test_manual_pdf_is_matched_and_used_first(db, settings, web):
    _, calls = web
    title = "Structured Retrieval for Temporal Questions"
    mine = add(db, title=title, authors=["Bo Chen", "Ann Lee"], arxiv_id="2601.00001")
    add(db, title="Temporal Questions Revisited Again", authors=["Ann Lee"])
    put_pdf(settings, "3805712.pdf", f"{title} Ann Lee, Bo Chen Abstract {LONG}")
    assert title in sources.get_fulltext(db, settings, mine)
    assert sources.imported(db, settings) == {mine}
    assert not calls
    assert (settings.data_dir / "pdf" / "3805712.pdf").exists()


def test_manual_pdf_is_not_matched_when_unsure(db, settings, web):
    title = "Structured Retrieval for Temporal Questions"
    add(db, title=title, authors=["Bo Chen"])
    add(db, title="Graph Memory for Long Running Agents", authors=["Bo Chen"])
    short = add(db, title="RAG Survey", authors=["Bo Chen"], doi="10.1/77")
    cases = {
        "other-author.pdf": f"{title} Cy Wu {LONG}",
        "cited-later.pdf": f"Another Paper Bo Chen {LONG * 5} {title}",
        "two.pdf": f"{title} Graph Memory for Long Running Agents Bo Chen {LONG}",
        "short.pdf": f"RAG Survey Bo Chen {LONG}",
        "longer-doi.pdf": f"RAG Survey Bo Chen doi.org/10.1/771 {LONG}",
        "broken.pdf": "",
        "paper-999.pdf": LONG,
    }
    for name, text in cases.items():
        put_pdf(settings, name, text)
    found = {pdf.name: pdf for pdf in manual.scan(db, settings)}
    assert set(found) == set(cases)
    assert all(pdf.paper_id is None and pdf.problem for pdf in found.values())
    put_pdf(settings, "doi.pdf", f"RAG Survey Bo Chen doi.org/10.1/77 {LONG}")
    put_pdf(settings, f"paper-{short}.pdf", LONG)
    found = {pdf.name: pdf.paper_id for pdf in manual.scan(db, settings)}
    assert found["doi.pdf"] == found[f"paper-{short}.pdf"] == short


def test_manual_pdf_prefers_the_longer_title(db, settings, web):
    add(db, title="Structured Retrieval for Questions", authors=["Bo Chen"])
    longer = add(db, title="Structured Retrieval for Questions Extended", authors=["Bo Chen"])
    put_pdf(settings, "a.pdf", f"Structured Retrieval for Questions Extended Bo Chen {LONG}")
    assert sources.imported(db, settings) == {longer}


def arxiv_feed(title: str, author: str) -> bytes:
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:o="http://a9.com/-/spec/opensearch/1.1/"><o:totalResults>1</o:totalResults>'
        f"<entry><id>http://arxiv.org/abs/2501.00001v1</id><title>{title}</title>"
        "<published>2025-01-02T00:00:00Z</published><summary>We study RAG.</summary>"
        f"<author><name>{author}</name></author></entry></feed>"
    ).encode()


def test_openalex_window_can_start_earlier(db, settings, web):
    routes, calls = web
    routes["api.openalex.org"] = reply()
    today = date.today()
    for since in (None, today - timedelta(days=3), date(2025, 1, 1)):
        sources.fetch(db, settings, sources=["openalex"], since=since)
    starts = [
        re.search(r"from_publication_date:([\d-]+)", c.url.params["filter"])[1] for c in calls
    ]
    # 前兩次範圍相同，直接用快取。
    assert starts == [str(today - timedelta(days=365)), "2025-01-01"]


@pytest.mark.parametrize(("author", "abstract"), [("Ann Lee", "We study RAG."), ("Bo Wu", None)])
def test_openalex_missing_abstract_comes_from_arxiv(db, settings, web, author, abstract):
    routes, _ = web
    routes["api.openalex.org"] = reply(work(abstract_inverted_index=None))
    routes["export.arxiv.org"] = arxiv_feed("A RAG Paper", author)
    assert sources.fetch(db, settings, sources=["openalex"]).errors == {}
    assert db.one("SELECT abstract FROM papers")[0] == abstract


def test_openalex_survives_arxiv_failure(db, settings, web):
    routes, _ = web
    routes["api.openalex.org"] = reply(work(abstract_inverted_index=None))
    routes["export.arxiv.org"] = httpx.Response(429)
    report = sources.fetch(db, settings, sources=["openalex"])
    assert (report.inserted, report.errors) == (1, {})


def test_ecir_uses_arxiv_abstracts_to_choose(db, settings, web):
    routes, calls = web

    def item(number: int, title: str) -> dict:
        return {
            "DOI": f"10.1007/{number}",
            "title": [title],
            "author": [{"given": "Ann", "family": "Lee"}],
            "container-title": ["Lecture Notes in Computer Science", ecir.BOOK],
            "published": {"date-parts": [[2025]]},
        }

    found = [item(1, "Asking Better Questions"), item(2, "Music Charts"), item(3, "RAG at Work")]
    routes["api.crossref.org"] = json.dumps({"message": {"items": found}}).encode()
    routes["export.arxiv.org"] = arxiv_feed("Asking Better Questions", "Ann Lee")
    report = sources.fetch(db, settings, sources=["ecir"], since=date(2025, 3, 1))
    assert (report.inserted, report.skipped, report.errors) == (2, 1, {})
    assert "from-pub-date:2025-01-01" in calls[0].url.params["filter"]
    rows = db.all("SELECT venue, abstract, backlog FROM papers ORDER BY doi")
    assert [tuple(r) for r in rows] == [("ECIR 2025", "We study RAG.", 1), ("ECIR 2025", None, 1)]
