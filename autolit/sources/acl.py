"""ACL Anthology：從官方 GitHub 的 XML 讀取 ACL 系列會議與期刊。"""

from __future__ import annotations

from datetime import date
from functools import partial

from lxml import etree

from autolit.core import Paper, PubStatus
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter, editions
from autolit.sources.http import SourceError

XML_URL = "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/{}.xml"
SITE = "https://aclanthology.org"
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
_SKIP_VOLUMES = {"tutorials", "tutorial"}
_LABELS = {
    "srw": "Student Research Workshop",
    "industry": "Industry",
    "demo": "Demo",
    "demos": "Demo",
}
_MONTHS = (
    "january february march april may june july august september october november december"
).split()


def jobs(ctx: Context) -> dict[str, Job]:
    events = editions(ctx.settings.sources.acl_events, ctx.today, "-")
    return {f"acl:{event}": partial(_fetch, ctx, event) for event in events}


def _fetch(ctx: Context, event: str) -> Batch:
    name, _, year = event.rpartition("-")
    if not name or not year.isdigit():
        raise SourceError(f"acl_events 的格式應為「會議-年份」：{event}")
    # 尚未公開的名單會得到 NotFound，由執行狀態標示為「尚未公開」。
    body = ctx.http.get(XML_URL.format(f"{year}.{name}"))
    return parse_collection(body, TopicFilter(ctx.settings))


def parse_collection(body: bytes, on_topic: TopicFilter) -> Batch:
    try:
        root = etree.fromstring(body, _PARSER)
    except etree.XMLSyntaxError as exc:
        raise SourceError("ACL Anthology 的檔案不是有效的 XML") from exc
    collection = root.get("id")
    batch = Batch()
    for volume in root.findall("volume"):
        if volume.get("id") in _SKIP_VOLUMES:
            continue
        year = int(volume.findtext("meta/year"))
        venue = _venue(collection.partition(".")[2], volume.get("id"), year)
        published = _date(volume.findtext("meta/month"), year)
        for node in volume.findall("paper"):
            if node.get("type") in ("frontmatter", "backmatter"):
                continue
            if node.find("retracted") is not None or node.find("removed") is not None:
                batch.skip("已撤回")
                continue
            title, abstract = _text(node.find("title")), _text(node.find("abstract"))
            if not title:
                batch.skip("缺少標題")
                continue
            if not on_topic(title, abstract):
                batch.skip("不符合主題詞")
                continue
            acl_id = f"{collection}-{volume.get('id')}.{node.get('id')}"
            paper = Paper(
                title=title,
                abstract=abstract,
                authors=[_name(a) for a in node.findall("author")],
                doi=node.findtext("doi"),
                acl_id=acl_id,
                venue=venue,
                year=year,
                published_at=published,
                pub_status=PubStatus.PUBLISHED,
                pub_evidence=f"ACL Anthology：{acl_id}",
                landing_url=f"{SITE}/{acl_id}/",
                pdf_url=f"{SITE}/{acl_id}.pdf" if node.find("pdf") is not None else None,
            )
            batch.records.append(Record(paper, acl_id, {"volume": volume.get("id")}))
    return batch


def _venue(event: str, volume: str, year: int) -> str:
    if event == "findings":
        return f"Findings of {volume.upper()} {year}"
    name = {"cl": "Computational Linguistics"}.get(event, event.upper())
    label = _LABELS.get(volume)
    return f"{name} {year} {label}" if label else f"{name} {year}"


def _date(month: str | None, year: int) -> date | None:
    # 期刊可能寫成「March」，會議可能寫成「July 2-7」。只取月份，不猜日期。
    word = (month or "").strip().lower().split(" ")[0].split("-")[0]
    return date(year, _MONTHS.index(word) + 1, 1) if word in _MONTHS else None


def _text(node: etree._Element | None) -> str | None:
    return " ".join("".join(node.itertext()).split()) or None if node is not None else None


def _name(author: etree._Element) -> str:
    return " ".join(p for p in (author.findtext("first"), author.findtext("last")) if p)
