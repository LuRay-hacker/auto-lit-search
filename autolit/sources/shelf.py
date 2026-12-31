"""系統下載過的論文 PDF：放在 data/papers/，以論文標題當檔名，永久保存，不自動刪除。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from urllib.parse import urlsplit

from autolit.core import Database, Settings, get_papers
from autolit.sources import arxiv, fulltext, manual
from autolit.sources.http import Http, SourceError

log = logging.getLogger("autolit.sources")
# Windows 的完整路徑通常不能超過 260 個字元。
_MAX_NAME = 120


def folder(settings: Settings) -> Path:
    return settings.data_dir / "papers"


def is_pdf(head: bytes) -> bool:
    return b"%PDF-" in head[:1024]


def save(settings: Settings, title: str, body: bytes, paper_id: int | None = None) -> Path:
    """存檔並回傳位置。內容相同時不重複存；同名但內容不同時加上編號，不覆蓋原檔。"""
    path = _place(settings, title, body, paper_id)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(body)
        temp.replace(path)
    return path


def move_cached(db: Database, settings: Settings, http: Http) -> int:
    """把暫存資料夾裡的 PDF 移到永久保存的資料夾。確認新檔完整後才刪除暫存檔。"""
    found = [path for path in http.cache_dir.glob("*.bin") if _starts_as_pdf(path)]
    if not found:
        return 0
    papers = {p.id: p for p in get_papers(db, [r[0] for r in db.all("SELECT id FROM papers")])}
    by_url = {url: p for p in papers.values() for url in fulltext.candidates(p)}
    rows = db.all("SELECT id, title_key, authors, doi FROM papers")
    todo = []
    for path in found:
        url = _url(path)
        todo.append((path, url, by_url.get(url) or papers.get(_by_text(settings, url, rows))))
    titles = _arxiv_titles(http, [url for _, url, paper in todo if paper is None])
    moved = 0
    for path, url, paper in todo:
        arxiv_id = _arxiv_id(url)
        if paper is None and arxiv_id and arxiv_id not in titles:
            continue  # 暫時查不到標題，下次再試
        title = paper.title if paper else titles.get(arxiv_id) or urlsplit(url).path.split("/")[-1]
        try:
            body = path.read_bytes()
            kept = save(settings, title.removesuffix(".pdf"), body, paper.id if paper else None)
            if kept.read_bytes() != body:
                continue
            path.unlink()
            path.with_suffix(".json").unlink(missing_ok=True)
            moved += 1
        except OSError as exc:
            # 留在原處，下次再試。清理暫存檔時也會略過 PDF。
            log.warning("無法移動 PDF %s：%s", path.name, exc)
    return moved


def _url(path: Path) -> str:
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["url"]
    except (OSError, ValueError, KeyError):
        return ""


def _arxiv_id(url: str) -> str | None:
    found = re.search(r"arxiv\.org/pdf/(\d{4}\.\d{4,5})", url)
    return found.group(1) if found else None


def _arxiv_titles(http: Http, urls: list[str]) -> dict[str | None, str]:
    """研究提案查過、但沒有收錄的論文，向 arXiv 查標題。"""
    ids = sorted({found for url in urls if (found := _arxiv_id(url))})
    try:
        return {r.paper.arxiv_id: r.paper.title for r in arxiv.lookup(http, ids)} if ids else {}
    except SourceError as exc:
        log.warning("無法查詢 PDF 的標題：%s", exc)
        return {}


def _place(settings: Settings, title: str, body: bytes, paper_id: int | None) -> Path:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", title)
    name = re.sub(r"\s+", " ", name)[:_MAX_NAME].strip(" .") or "未命名"
    labels = ["", *([f" (paper-{paper_id})"] if paper_id is not None else [])]
    labels += [f"{labels[-1]} ({n})" for n in range(2, 1000)]
    for label in labels:
        path = folder(settings) / f"{name}{label}.pdf"
        if not path.exists() or path.read_bytes() == body:
            return path
    raise OSError(f"同名的檔案太多：{name}")


def _starts_as_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            return is_pdf(file.read(1024))
    except OSError:
        return False


def _by_text(settings: Settings, url: str, rows: list) -> int | None:
    """網址對不到論文時，用已轉好的文字找標題與作者。"""
    cache = fulltext.text_path(settings, url)
    if not cache.exists():
        return None
    text = cache.read_text(encoding="utf-8")
    return manual._match(manual.ManualPdf("", text), rows).paper_id
