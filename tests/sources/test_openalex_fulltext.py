"""OpenAlex、JMLR 與全文的離線測試。固定資料都是虛構的。"""

from __future__ import annotations

import json

import httpx
import pytest

from autolit import sources
from autolit.core import Paper, PubStatus, get_paper, upsert_paper
from autolit.sources import fulltext, jmlr, openalex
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
    batch = jmlr.parse_volume(page, 2026, TopicFilter(settings.topics))
    [record] = batch.records
    assert record.paper.authors == ["Ann Lee", "Bo Chen"]
    assert record.paper.pdf_url == "https://www.jmlr.org/papers/volume27/1/1.pdf"
    assert (record.external_id, record.paper.venue) == ("v27/1.html", "JMLR 2026")
    with pytest.raises(SourceError):
        jmlr.parse_volume(b"<html></html>", 2026, TopicFilter(settings.topics))


def test_fulltext_is_read_once(db, settings, web):
    routes, calls = web
    paper_id = add(db, arxiv_id="2601.00001")
    routes["export.arxiv.org/pdf"] = pdf(LONG)
    assert "Retrieval helps language models." in sources.get_fulltext(db, settings, paper_id)
    sources.get_fulltext(db, settings, paper_id)
    assert len(calls) == 1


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
