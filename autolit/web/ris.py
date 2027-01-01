"""RIS 匯出。Zotero 無法直接寫入時，使用者可以自行匯入這個檔案。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from autolit.core import Paper, PubStatus

_JOURNAL = re.compile(
    r"\b(journal|transactions|letters|review|TACL|TOIS|TKDE|JMLR|TMLR|TPAMI)\b"
    r"|^(Nature|Machine Learning|Neural Computation|Neurocomputing|Proceedings of the IEEE"
    r"|Communications of the ACM|Computer Networks|Foundations and Trends|IPM)\b",
    re.I,
)


def kind(paper: Paper) -> Literal["preprint", "journal", "conference"]:
    """資料庫沒有刊物類型，只能從名稱判斷。沒有正式發表依據的一律當預印本。"""
    if paper.pub_status is not PubStatus.PUBLISHED or not paper.venue:
        return "preprint"
    return "journal" if _JOURNAL.search(paper.venue) else "conference"


def split_name(name: str) -> tuple[str, str]:
    """回傳（姓, 名）。單一詞的名稱沒有名。"""
    if "," in name:
        last, first = name.split(",", 1)
        return last.strip(), first.strip()
    first, _, last = name.strip().rpartition(" ")
    return last, first.strip()


def to_ris(papers: Iterable[Paper]) -> str:
    # RIS 沒有預印本類型；UNPD（未出版）可避免 Zotero 把它當成期刊論文。
    lines: list[str] = []
    for paper in papers:
        form = kind(paper)
        fields = [("TY", {"preprint": "UNPD", "journal": "JOUR", "conference": "CONF"}[form])]
        fields.append(("TI", paper.title))
        for author in paper.authors:
            last, first = split_name(author)
            fields.append(("AU", f"{last}, {first}" if first else last))
        if paper.published_at:
            fields.append(("DA", paper.published_at.strftime("%Y/%m/%d")))
        year = paper.year or (paper.published_at.year if paper.published_at else None)
        fields += [
            ("PY", year),
            (
                "T2" if form != "preprint" else "PB",
                paper.venue if form != "preprint" else "arXiv" if paper.arxiv_id else None,
            ),
            ("AB", paper.abstract),
            ("DO", paper.doi),
            ("UR", paper.landing_url),
            ("AN", f"arXiv:{paper.arxiv_id}" if paper.arxiv_id else None),
        ]
        lines += [f"{tag}  - {' '.join(str(value).split())}" for tag, value in fields if value]
        lines += ["ER  - ", ""]
    return "\r\n".join(lines)
