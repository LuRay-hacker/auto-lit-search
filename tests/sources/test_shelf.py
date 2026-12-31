from __future__ import annotations

import hashlib
import json
import os

from autolit.core import Paper, upsert_paper
from autolit.sources import fulltext, shelf
from autolit.sources.base import Record
from autolit.sources.http import Http, SourceError, prune_cache

PDF = b"%PDF-1.7 body"


def add(db, title, **extra):
    paper = Paper(title=title, authors=["Bo Chen"], **extra)
    return upsert_paper(db, paper, source="arxiv", external_id=title)[0]


def cache(settings, url, body, *, days=0):
    folder = settings.data_dir / "cache" / "http"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{hashlib.sha256(url.encode()).hexdigest()}.bin"
    path.write_bytes(body)
    path.with_suffix(".json").write_text(json.dumps({"url": url}), encoding="utf-8")
    old = path.stat().st_mtime - days * 86400
    os.utime(path, (old, old))
    return path


def names(settings):
    return sorted(p.name for p in shelf.folder(settings).iterdir())


def test_file_names_are_safe_and_nothing_is_overwritten(settings):
    first = shelf.save(settings, 'RAG: What/Why "Now"?', PDF, 1)
    assert first.name == "RAG What Why Now.pdf"
    assert shelf.save(settings, 'RAG: What/Why "Now"?', PDF, 1) == first
    other = shelf.save(settings, "RAG What Why Now", PDF + b"2", 2)
    assert other.name == "RAG What Why Now (paper-2).pdf"
    assert shelf.save(settings, "RAG What Why Now", PDF + b"3", 2).read_bytes() == PDF + b"3"
    assert first.read_bytes() == PDF and other.read_bytes() == PDF + b"2"
    assert len(shelf.save(settings, "長" * 400, PDF).name) < 130


def test_old_downloads_are_moved_and_never_pruned(db, settings, monkeypatch):
    add(db, "Graph Memory for Agents", arxiv_id="2601.00001")
    add(db, "Structured Retrieval for Temporal Questions")
    known = cache(settings, "https://export.arxiv.org/pdf/2601.00001", PDF + b"1", days=99)
    # 網址對不到論文時用文字比對，再不行就用網址的檔名。
    url = "https://proceedings.example.org/abc.pdf"
    cache(settings, url, PDF + b"2", days=99)
    text = "Structured Retrieval for Temporal Questions Bo Chen " + "x" * 500
    fulltext.save_text(fulltext.text_path(settings, url), text)
    cache(settings, "https://example.org/unknown-7.pdf", PDF + b"3", days=99)
    page = cache(settings, "https://example.org/feed", b"<xml/>", days=99)
    prune_cache(known.parent)
    assert known.exists() and not page.exists()  # 還沒移走的 PDF 不會被清掉
    cache(settings, "https://export.arxiv.org/pdf/2602.00002", PDF + b"4", days=99)
    found = Record(Paper(title="Cited Only", authors=["A"], arxiv_id="2602.00002"), "2602.00002")
    lookups = [SourceError("連不上"), [found]]

    def lookup(http, ids):
        assert ids == ["2602.00002"]
        result = lookups.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(shelf.arxiv, "lookup", lookup)
    http = Http(known.parent)
    assert shelf.move_cached(db, settings, http) == 3  # 查不到標題的先留著
    assert shelf.move_cached(db, settings, http) == 1
    assert names(settings) == [
        "Cited Only.pdf",
        "Graph Memory for Agents.pdf",
        "Structured Retrieval for Temporal Questions.pdf",
        "unknown-7.pdf",
    ]
    assert not list(known.parent.iterdir())
    assert shelf.move_cached(db, settings, http) == 0


def test_cached_file_stays_when_it_cannot_be_moved(db, settings, monkeypatch):
    path = cache(settings, "https://example.org/a.pdf", PDF)

    def full(*args):
        raise OSError("磁碟已滿")

    monkeypatch.setattr(shelf, "save", full)
    assert shelf.move_cached(db, settings, Http(path.parent)) == 0
    assert path.read_bytes() == PDF
