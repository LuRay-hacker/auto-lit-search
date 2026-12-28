"""使用者自己下載的 PDF：放進 data/pdf/，自動配對論文。只讀取，不移動也不刪除原檔。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from autolit.core import Database, Settings
from autolit.core.text import author_key, title_key
from autolit.sources import fulltext
from autolit.sources.http import SourceError

# 只在開頭找標題與作者，避免把內文引用的論文當成這一篇。
_HEAD = 4000
# 去掉空白與標點後短於這個長度的標題容易誤配，要另外找到 DOI 才算。
_MIN_TITLE = 20
_NAMED = re.compile(r"paper-(\d+)(?:\s*\(\d+\))?", re.I)


@dataclass
class ManualPdf:
    name: str
    text: str | None = None
    paper_id: int | None = None
    # 沒有配對成功的原因，直接顯示給使用者。
    problem: str | None = None


def folder(settings: Settings) -> Path:
    return settings.data_dir / "pdf"


def scan(db: Database, settings: Settings) -> list[ManualPdf]:
    """讀取資料夾中的全部 PDF 並配對，新的在前。每次重新配對，之後才收錄的論文也配得到。"""
    try:
        paths = [p for p in folder(settings).iterdir() if p.suffix.lower() == ".pdf"]
        paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    if not paths:
        return []
    papers = db.all("SELECT id, title_key, authors, doi FROM papers")
    return [_match(_load(settings, path), papers) for path in paths]


def text_for(db: Database, settings: Settings, paper_id: int) -> str | None:
    return next((pdf.text for pdf in scan(db, settings) if pdf.paper_id == paper_id), None)


def _load(settings: Settings, path: Path) -> ManualPdf:
    try:
        stat = path.stat()
        key = f"manual:{path.name}:{stat.st_size}:{stat.st_mtime_ns}"
        cache = fulltext.text_path(settings, key)
        if cache.exists():
            return ManualPdf(path.name, cache.read_text(encoding="utf-8"))
        text = fulltext.extract(path.read_bytes())
    except (OSError, SourceError):
        return ManualPdf(path.name, problem="檔案無法開啟，可能沒有下載完整")
    if not text:
        return ManualPdf(path.name, problem="沒有可讀的文字，可能是掃描檔")
    fulltext.save_text(cache, text)
    return ManualPdf(path.name, text)


def _match(pdf: ManualPdf, papers: list) -> ManualPdf:
    if pdf.text is None:
        return pdf
    # 使用者用檔名指定時，以使用者為準。
    if named := _NAMED.fullmatch(Path(pdf.name).stem):
        wanted = int(named.group(1))
        if any(row["id"] == wanted for row in papers):
            pdf.paper_id = wanted
        else:
            pdf.problem = f"沒有編號 {wanted} 的論文"
        return pdf
    head = pdf.text[:_HEAD]
    compact, plain = title_key(head), re.sub(r"\s", "", head).lower()
    found = [row for row in papers if _is_same(row, compact, plain)]
    # 一個標題包含另一個時，取較完整的。
    found = [
        row
        for row in found
        if not any(row["title_key"] in o["title_key"] and row["id"] != o["id"] for o in found)
    ]
    if len(found) == 1:
        pdf.paper_id = found[0]["id"]
    elif found:
        pdf.problem = "可能是不只一篇論文，無法確定"
    else:
        pdf.problem = "找不到標題與作者都相符的論文"
    return pdf


def _is_same(row, compact: str, plain: str) -> bool:
    title = row["title_key"]
    if not title or title not in compact:
        return False
    if row["doi"] and re.search(re.escape(row["doi"]) + r"(?!\d)", plain):
        return True
    names = [author_key(name) for name in json.loads(row["authors"])]
    return len(title) >= _MIN_TITLE and any(len(n) > 1 and n in compact for n in names)
