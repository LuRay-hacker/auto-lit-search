"""JMLR：OpenAlex 幾乎沒有收錄，直接讀官方網站的當期目錄。"""

from __future__ import annotations

from functools import partial
from urllib.parse import urljoin

from lxml import html

from autolit.core import Paper, PubStatus
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter
from autolit.sources.http import NotFound, SourceError

SITE = "https://www.jmlr.org"
# 第 1 卷是 2000 年，之後每年一卷。
_FIRST_YEAR = 1999


def jobs(ctx: Context) -> dict[str, Job]:
    return {"jmlr": partial(_fetch, ctx)}


def _fetch(ctx: Context) -> Batch:
    batch = Batch()
    # 年初當期卷幾乎是空的，一併讀前一年。
    for year in (ctx.today.year - 1, ctx.today.year):
        url = f"{SITE}/papers/v{year - _FIRST_YEAR}/"
        try:
            body = ctx.http.get(url)
        except NotFound:
            if year == ctx.today.year:
                continue
            raise
        part = parse_volume(body, year, TopicFilter(ctx.settings.topics))
        for record in part.records:
            record.paper.abstract = parse_abstract(ctx.http.get(record.paper.landing_url))
            batch.records.append(record)
        for reason, number in part.skipped.items():
            batch.skipped[reason] = batch.skipped.get(reason, 0) + number
    return batch


def parse_volume(body: bytes, year: int, on_topic: TopicFilter) -> Batch:
    """目錄只有標題，因此只用標題比對主題詞。"""
    entries = html.fromstring(body.decode("utf-8", "replace")).xpath("//dl[dt and dd]")
    if not entries:
        raise SourceError("JMLR 目錄的格式不如預期")
    batch = Batch()
    for entry in entries:
        title = " ".join(entry.find("dt").text_content().split())
        links = {a.text_content().strip(): a.get("href") for a in entry.iter("a")}
        if "abs" not in links or not on_topic(title):
            batch.skip("不符合主題詞")
            continue
        landing = urljoin(SITE, links["abs"])
        paper = Paper(
            title=title,
            authors=[a.strip() for a in "".join(entry.xpath("(.//i)[1]//text()")).split(",")],
            venue=f"JMLR {year}",
            year=year,
            pub_status=PubStatus.PUBLISHED,
            pub_evidence=f"JMLR 第 {year - _FIRST_YEAR} 卷目錄",
            landing_url=landing,
            pdf_url=urljoin(SITE, links["pdf"]) if "pdf" in links else None,
            code_url=links.get("code"),
        )
        batch.records.append(Record(paper, landing.rsplit("/papers/", 1)[-1]))
    return batch


def parse_abstract(body: bytes) -> str | None:
    nodes = html.fromstring(body.decode("utf-8", "replace")).xpath("//*[@class='abstract']")
    return " ".join(nodes[0].text_content().split()) or None if nodes else None
