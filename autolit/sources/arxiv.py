"""arXiv：取回分類中的新論文，再依主題規則挑選。"""

from __future__ import annotations

import re
from datetime import date, timedelta

from lxml import etree

from autolit.core import Paper, PubStatus, Settings
from autolit.core.text import says_withdrawn
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter
from autolit.sources.http import DAY, Http, SourceError

API = "https://export.arxiv.org/api/query"
PAGE_SIZE = 1000
# 一次查一週。arXiv 不適合翻太多頁，漏跑很久時也不會超過上限。
_WINDOW = timedelta(days=7)
_IDS_PER_QUERY = 100
# 幾天前的日期不會再變。arXiv 常在翻頁途中限制連線，留下已抓到的頁，隔天才能接著抓。
_PAST_AGE = timedelta(days=14)
_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "x": "http://arxiv.org/schemas/atom",
    "o": "http://a9.com/-/spec/opensearch/1.1/",
}
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)

_ACCEPTED = re.compile(
    r"\b(accepted|to appear|to be (?:published|presented)|published (?:in|at|as)"
    r"|camera[- ]ready|(?:oral|spotlight|poster) (?:at|presentation)|in proceedings)\b",
    re.I,
)
_NOT_ACCEPTED = re.compile(
    r"\b(submitted|under (?:review|submission)|in submission|not (?:yet )?accepted)\b", re.I
)
_VENUES = re.compile(
    r"\b(NeurIPS|ICML|ICLR|COLM|AAAI|IJCAI|AACL|EACL|NAACL|EMNLP|ACL|TACL|SIGIR|ECIR|ICTIR|CIKM"
    r"|WSDM|KDD|WWW|TheWebConf|The Web Conference|RecSys|CVPR|ICCV|ECCV|TOIS|TKDE|TMLR|JMLR"
    r"|COLING|LREC)\b(?:[-\s']{0,2}(20\d\d|\d\d)\b)?",
)


def jobs(ctx: Context) -> dict[str, Job]:
    return {"arxiv": lambda: _fetch(ctx)}


def _fetch(ctx: Context) -> Batch:
    """取回分類中的全部新論文，在電腦上挑選。

    arXiv 的查詢語法無法表達「同時出現」等規則，分開寫兩套又會不一致。
    這些分類一週約三千篇，只要三、四次連線。
    """
    on_topic = TopicFilter(ctx.settings)
    batch, seen = Batch(), set()
    start = ctx.since("arxiv")
    while start <= ctx.today:
        end = min(start + _WINDOW - timedelta(days=1), ctx.today)
        for record in search(ctx.http, build_query(ctx, start, end), keep=False):
            if record.external_id in seen:
                continue
            seen.add(record.external_id)
            # 已撤回的照樣記錄，才能排除先前收過的同一篇，見 withdrawn_papers。
            if on_topic(record.paper.title, record.paper.abstract):
                batch.records.append(record)
            else:
                batch.skip("不符合主題詞")
        start = end + timedelta(days=1)
    return batch


def submitted(http: Http, settings: Settings, since: date, until: date) -> list[Record]:
    """分類中指定日期的全部論文，不套用主題規則。until 要是幾天前，內容才不會再變。"""
    ctx = Context(settings, http, lambda job: since, until)
    return search(http, build_query(ctx, since, until), max_age=_PAST_AGE, empty=False)


def build_query(ctx: Context, since: date, until: date) -> str:
    categories = " OR ".join(f"cat:{c}" for c in ctx.settings.sources.arxiv_categories)
    return f"({categories}) AND submittedDate:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]"


def lookup(http: Http, ids: list[str]) -> list[Record]:
    """依編號取回最新版本的資料。查不到的編號不會出現在結果中。"""
    records = []
    for start in range(0, len(ids), _IDS_PER_QUERY):
        group = ids[start : start + _IDS_PER_QUERY]
        params = {"id_list": ",".join(group), "max_results": str(len(group))}
        records += parse_feed(http.get(API, params))[1]
    return records


def search(
    http: Http, query: str, *, keep: bool = True, max_age: timedelta = DAY, empty: bool = True
) -> list[Record]:
    """取回查詢的全部結果。頁數不齊時視為失敗，不當成「沒有更多論文」。

    empty 為 False 時，一篇都沒有也視為失敗，而且不存快取，下次會重新連線。
    """
    records: dict[str, Record] = {}
    start, total = 0, 1
    while start < total:
        params = {
            "search_query": query,
            "start": str(start),
            "max_results": str(PAGE_SIZE),
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        body = http.get(API, params, max_age=max_age, check=_check_page(start, empty), keep=keep)
        total, page, size = parse_feed(body)
        records.update((record.external_id, record) for record in page)
        start += size
    return list(records.values())


def _check_page(start: int, empty: bool):
    def check(body: bytes) -> None:
        total, _, size = parse_feed(body)
        if not total and not empty:
            raise SourceError("arXiv 沒有回傳任何論文")
        if size == 0 and start < total:
            raise SourceError(f"arXiv 結果不完整：共 {total} 篇，第 {start} 篇起是空頁")

    return check


def parse_feed(body: bytes) -> tuple[int, list[Record], int]:
    """回傳總筆數、論文，以及這一頁的項目數。"""
    try:
        root = etree.fromstring(body, _PARSER)
    except etree.XMLSyntaxError as exc:
        raise SourceError("arXiv 回傳的內容不是有效的 XML") from exc
    total = root.findtext("o:totalResults", namespaces=_NS)
    if total is None:
        raise SourceError("arXiv 回傳的格式不如預期")
    entries = root.findall("a:entry", _NS)
    for entry in entries:
        if "/api/errors" in (entry.findtext("a:id", "", _NS)):
            raise SourceError(f"arXiv 查詢錯誤：{entry.findtext('a:summary', '', _NS)[:200]}")
    return int(total), [_record(entry) for entry in entries], len(entries)


def _record(entry: etree._Element) -> Record:
    def text(path: str) -> str | None:
        value = entry.findtext(path, namespaces=_NS)
        return " ".join(value.split()) or None if value else None

    published = date.fromisoformat(text("a:published")[:10])
    comment, journal, doi = text("x:comment"), text("x:journal_ref"), text("x:doi")
    status, venue, evidence = publication_claim(comment, journal)
    paper = Paper(
        title=text("a:title"),
        abstract=text("a:summary"),
        authors=[" ".join(n.text.split()) for n in entry.findall("a:author/a:name", _NS) if n.text],
        doi=doi,
        arxiv_id=text("a:id"),
        venue=venue,
        year=published.year,
        published_at=published,
        pub_status=status,
        pub_evidence=evidence,
        code_url=_code_url(comment, text("a:summary")),
    )
    paper.landing_url = f"https://arxiv.org/abs/{paper.arxiv_id}"
    paper.pdf_url = f"https://arxiv.org/pdf/{paper.arxiv_id}"
    raw = {
        "categories": [c.get("term") for c in entry.findall("a:category", _NS)],
        "comment": comment,
        "journal_ref": journal,
        "updated": text("a:updated"),
    }
    if says_withdrawn(comment) or says_withdrawn(paper.abstract):
        raw["withdrawn"] = True
    return Record(paper, paper.arxiv_id, raw)


def publication_claim(
    comment: str | None, journal: str | None
) -> tuple[PubStatus, str | None, str | None]:
    """從作者填寫的欄位判斷是否自稱已錄取。回傳狀態、會議、依據。"""
    if journal:
        # 有些作者會填整條引用文獻，太長就不當成刊名。
        venue = _venue(journal) or (journal if len(journal) <= 80 else None)
        return PubStatus.CLAIMED, venue, f"arXiv journal_ref：{journal}"
    if comment and _ACCEPTED.search(comment) and not _NOT_ACCEPTED.search(comment):
        return PubStatus.CLAIMED, _venue(comment), f"arXiv comment：{comment}"
    return PubStatus.PREPRINT, None, None


def _venue(text: str) -> str | None:
    match = _VENUES.search(text)
    if not match:
        return None
    name, year = match.groups()
    if year:
        name += f" {year if len(year) == 4 else '20' + year}"
    return f"{name} Workshop" if re.search(r"workshop", text, re.I) else name


def _code_url(*texts: str | None) -> str | None:
    for text in texts:
        match = re.search(r"https?://(?:www\.)?git(?:hub|lab)\.com/[\w.-]+/[\w.-]+", text or "")
        if match:
            return match.group().rstrip(".")
    return None
