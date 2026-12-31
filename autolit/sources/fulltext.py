"""取得合法免費的全文。只用 arXiv、會議官方論文集與 OpenAlex 標示的公開版本。"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path
from urllib.parse import urlsplit

import pypdfium2

from autolit.core import Paper, Settings
from autolit.sources.http import Denied, Http, NotFound, SourceError

log = logging.getLogger("autolit.sources")
_MAX_PAGES = 150
# PDFium 不能同時在多個執行緒使用，網頁與流程都可能讀 PDF。
_PDFIUM = threading.Lock()
# 不嘗試下載的網站：OpenReview 需要人工驗證；ACM 開放免費閱讀，但政策禁止用程式下載。
_BLOCKED_HOSTS = {"openreview.net", "dl.acm.org"}


def candidates(paper: Paper) -> list[str]:
    urls = []
    if paper.arxiv_id:
        # arXiv 指定給程式使用的主機。
        urls.append(f"https://export.arxiv.org/pdf/{paper.arxiv_id}")
    if paper.acl_id:
        urls.append(f"https://aclanthology.org/{paper.acl_id}.pdf")
    if paper.pdf_url and not re.match(r"https?://(www\.|export\.)?arxiv\.org/", paper.pdf_url):
        urls.append(paper.pdf_url)
    allowed = [u for u in urls if urlsplit(u).hostname not in _BLOCKED_HOSTS]
    return list(dict.fromkeys(allowed))


def read(http: Http, settings: Settings, urls: list[str], paper: Paper) -> str | None:
    """依序嘗試，下載到的 PDF 永久保存。都沒有免費版時回傳 None；有來源只是暫時失敗時丟出例外。"""
    problem: SourceError | None = None
    for url in urls:
        cache = text_path(settings, url)
        if cache.exists():
            return cache.read_text(encoding="utf-8")
        try:
            body = http.get(url, check=_check_pdf, keep=False)
            _keep(settings, paper, body)
            text = extract(body)
        except (NotFound, Denied):
            continue
        except SourceError as exc:
            problem = exc
            continue
        if text:
            save_text(cache, text)
            return text
    if problem:
        raise problem
    return None


def _keep(settings: Settings, paper: Paper, body: bytes) -> None:
    from autolit.sources import shelf

    try:
        shelf.save(settings, paper.title, body, paper.id)
    except OSError as exc:
        # 例如磁碟已滿。文字仍可使用，不影響推薦。
        log.warning("無法保存 PDF「%s」：%s", paper.title, exc)


def extract(body: bytes) -> str | None:
    """PDF 轉純文字。掃描檔沒有文字層，回傳 None。"""
    with _PDFIUM:
        return clean(_raw_text(body))


def _raw_text(body: bytes) -> str:
    try:
        document = pypdfium2.PdfDocument(body)
    except pypdfium2.PdfiumError as exc:
        raise SourceError("PDF 無法開啟") from exc
    try:
        pages = []
        for index in range(min(len(document), _MAX_PAGES)):
            page = document[index]
            text_page = page.get_textpage()
            pages.append(text_page.get_text_bounded())
            text_page.close()
            page.close()
    finally:
        document.close()
    return "\n\n".join(pages)


def clean(text: str) -> str | None:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # PDFium 用 U+FFFE 或 U+0002 標示行尾斷字，直接接回原字。
    text = re.sub(r"[\ufffe\u0002]\n?", "", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\ud800-\udfff]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) >= 500 else None


def _check_pdf(body: bytes) -> None:
    # 有些網址會回傳登入頁或說明頁，不是 PDF 就視為沒有免費版。
    if b"%PDF-" not in body[:1024]:
        raise NotFound("這個網址沒有提供 PDF")


def save_text(cache: Path, text: str) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(cache)


def text_path(settings: Settings, key: str) -> Path:
    digest = hashlib.sha256(key.encode()).hexdigest()[:32]
    return settings.data_dir / "fulltext" / f"{digest}.txt"
