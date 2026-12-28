"""會議官方論文集：ICML（PMLR）、NeurIPS、ICLR。PDF 免費公開，也不擋程式下載。

會議名單常常只有 OpenReview 連結，論文集出版後可改用這裡的正式版本。
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from datetime import timedelta
from urllib.parse import urljoin

from autolit.core import Paper
from autolit.core.text import title_key
from autolit.sources.http import Http, NotFound, SourceError

_PMLR = "https://proceedings.mlr.press/"
_SITES = {"NeurIPS": "https://proceedings.neurips.cc", "ICLR": "https://proceedings.iclr.cc"}
_VENUE = re.compile(r"(ICML|NeurIPS|ICLR) (20\d\d)\b(?!.*workshop)", re.I)
_LINK = re.compile(r'<a title="paper title" href="([^"]+)">(.*?)</a>', re.S)
_ENTRY = re.compile(r'<p class="title">(.*?)</p>.*?<a href="([^"]+\.pdf)"', re.S)
# 目錄有數 MB，出版後很少變動。尚未出版時不會存快取，下次會再查。
_INDEX_AGE = timedelta(days=7)


def pdf_url(http: Http, paper: Paper) -> str | None:
    """標題完全相同才採用。論文集還沒出版或沒有收錄時回傳 None。"""
    match = _VENUE.match(paper.venue or "")
    if not match:
        return None
    name, year = match.groups()
    wanted = title_key(paper.title)
    try:
        entries = _icml(http, year) if name.upper() == "ICML" else _hosted(http, name, year)
        return next((url for title, url in entries if _key(title) == wanted), None)
    except NotFound:
        return None


def _icml(http: Http, year: str) -> Iterator[tuple[str, str]]:
    volumes = http.get(_PMLR, max_age=_INDEX_AGE).decode("utf-8", "replace")
    volume = re.search(rf'href="(v\d+)"><b>[^<]*</b></a> Proceedings of ICML {year}\s*<', volumes)
    if not volume:
        return
    entries = _ENTRY.findall(_page(http, urljoin(_PMLR, f"{volume.group(1)}/")))
    if not entries:
        raise SourceError("PMLR 目錄的格式不如預期")
    yield from entries


def _hosted(http: Http, name: str, year: str) -> Iterator[tuple[str, str]]:
    site = next(url for key, url in _SITES.items() if key.lower() == name.lower())
    root = f"/paper_files/paper/{year}"
    index = _page(http, site + root)
    # NeurIPS 2025 起，主會議另有一頁目錄。
    volumes = dict.fromkeys(re.findall(rf'href="({root}/vol[^"/]+)"', index))
    entries = [e for page in (index, *(_page(http, site + v) for v in volumes)) for e in
               _LINK.findall(page)]  # fmt: skip
    if not entries:
        raise SourceError(f"{name} 論文集目錄的格式不如預期")
    for link, title in entries:
        path = link.replace("/hash/", "/file/").replace("-Abstract", "-Paper")
        yield title, site + re.sub(r"\.html$", ".pdf", path)


def _page(http: Http, url: str) -> str:
    return http.get(url, max_age=_INDEX_AGE).decode("utf-8", "replace")


def _key(title: str) -> str:
    return title_key(html.unescape(re.sub(r"<[^>]+>", "", title)))
