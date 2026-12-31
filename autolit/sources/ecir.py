"""ECIR：論文集也收在 Springer 的 LNCS 叢書，改查 Crossref。"""

from __future__ import annotations

from datetime import date, timedelta

from autolit.sources import paperlists
from autolit.sources.base import Batch, Context, Job, TopicFilter
from autolit.sources.eccv import API, items, record, title_of
from autolit.sources.http import SourceError

BOOK = "Advances in Information Retrieval"
_WINDOW = timedelta(days=365)
_ROWS = 1000
# 摘要要逐批向 arXiv 查，約 20 次連線。結果保留久一點，每週重抓時不必重查。
_ABSTRACT_AGE = timedelta(days=28)


def jobs(ctx: Context) -> dict[str, Job]:
    return {"ecir": lambda: _fetch(ctx)}


def _fetch(ctx: Context) -> Batch:
    """一年只有兩百多篇，所以全部取回，補上摘要後再挑選。只看標題會漏掉很多。"""
    start = min(ctx.today - _WINDOW, ctx.since("ecir"))
    params = {
        # Springer 只登記年份，從 1 月 1 日查起才不會漏掉當年的。
        "filter": f"container-title:{BOOK},from-pub-date:{date(start.year, 1, 1)},"
        "type:book-chapter",
        "rows": str(_ROWS),
        "sort": "published",
        "select": "DOI,title,author,container-title,published,URL",
    }
    found = items(ctx.http.get(API, params))
    if len(found) >= _ROWS:
        raise SourceError("ECIR 的論文超過一次能取回的數量")
    every = Batch()
    # 順序固定，分批查摘要時才用得到快取。
    for item in sorted(found, key=lambda i: i["DOI"]):
        parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
        title = title_of(item)
        if title and parts and parts[0]:
            every.records.append(record(item, title, "ECIR", parts[0]))
    paperlists.fill_from_arxiv(ctx, every, max_age=_ABSTRACT_AGE)
    on_topic, batch = TopicFilter(ctx.settings), Batch()
    for entry in every.records:
        if on_topic(entry.paper.title, entry.paper.abstract):
            batch.records.append(entry)
        else:
            batch.skip("不符合主題詞")
    return batch
