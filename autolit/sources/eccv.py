"""ECCV：論文集收在 Springer 的 LNCS 叢書，OpenAlex 無法單獨篩出，改查 Crossref。"""

from __future__ import annotations

import html
import json
import re
from datetime import date, timedelta

from autolit.core import Paper, PubStatus
from autolit.sources import paperlists
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter
from autolit.sources.http import SourceError

API = "https://api.crossref.org/works"
_WINDOW = timedelta(days=365)
_ROWS = 500
_VENUE = re.compile(r"\bECCV (20\d\d)\b(?!.*workshop)", re.I)


def jobs(ctx: Context) -> dict[str, Job]:
    return {"eccv": lambda: _fetch(ctx)}


def _fetch(ctx: Context) -> Batch:
    """Crossref 依相關度排序，取前 500 筆後再用標題比對。它的回應很慢，相鄰主題併成一次查。"""
    on_topic = TopicFilter(ctx.settings)
    batch, seen = Batch(), set()
    topics, rules = ctx.settings.topics, ctx.settings.sources
    more = [*rules.match_phrases, *(t for rule in rules.match_combined for t in rule.title)]
    for terms in (topics.core_terms, topics.adjacent_terms, more):
        if not terms:
            continue
        term = " ".join(terms)
        params = {
            "filter": f"from-pub-date:{ctx.today - _WINDOW},type:book-chapter",
            "query.container-title": "Computer Vision ECCV",
            "query.title": term,
            "rows": str(_ROWS),
            "select": "DOI,title,author,container-title,published,URL",
        }
        for item in items(ctx.http.get(API, params)):
            if item["DOI"] in seen or not _VENUE.search(_containers(item)):
                continue
            seen.add(item["DOI"])
            title = title_of(item)
            if title and on_topic(title):
                year = int(_VENUE.search(_containers(item)).group(1))
                batch.records.append(record(item, title, "ECCV", year))
            else:
                batch.skip("不符合主題詞")
    # Springer 沒有把摘要交給 Crossref，用相同標題向 arXiv 補上。
    paperlists.fill_from_arxiv(ctx, batch)
    return batch


def items(body: bytes) -> list[dict]:
    try:
        return json.loads(body)["message"]["items"]
    except (ValueError, KeyError) as exc:
        raise SourceError("Crossref 回傳的格式不如預期") from exc


def _containers(item: dict) -> str:
    return " | ".join(item.get("container-title") or [])


def title_of(item: dict) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", (item.get("title") or [""])[0]))
    # Springer 的數學符號寫成 $$^2$$。
    return re.sub(r"\$\$\s*[\^_]?\{?([^$}]*)\}?\s*\$\$", r"\1", text)


def record(item: dict, title: str, conference: str, year: int) -> Record:
    parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
    paper = Paper(
        title=title,
        authors=[
            " ".join(p for p in (a.get("given"), a.get("family")) if p)
            for a in item.get("author") or []
        ],
        doi=item["DOI"],
        venue=f"{conference} {year}",
        year=year,
        published_at=date(*parts) if len(parts) == 3 else None,
        pub_status=PubStatus.PUBLISHED,
        pub_evidence=f"Crossref：{_containers(item)}",
        landing_url=f"https://doi.org/{item['DOI']}",
    )
    return Record(paper, item["DOI"].lower())
