"""OpenAlex：抓取其他來源沒有涵蓋的會議與期刊，並補上引用數與發表狀態。

沒有金鑰也能使用。每日免費額度以點數計算，搜尋一頁 10 點，用識別碼查詢 1 點。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from datetime import date, timedelta

from autolit.core import Paper, PubStatus, Settings
from autolit.core.text import author_key, title_key
from autolit.sources import paperlists
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter
from autolit.sources.http import Http, SourceError

log = logging.getLogger("autolit.sources")
API = "https://api.openalex.org/works"
FIELDS = (
    "id,doi,ids,title,type,publication_year,publication_date,primary_location,best_oa_location,"
    "locations,authorships,cited_by_count,is_retracted,abstract_inverted_index"
)
# 來源代碼與顯示名稱。ACL 系列、ICML、NeurIPS、ICLR、COLM 由專屬來源抓取，不列在這裡。
VENUES = {
    "S4210191458": "AAAI",
    "S4306419999": "IJCAI",
    "S4363608773": "SIGIR",
    "S7407088480": "WWW",
    "S4363608767": "KDD",
    "S4393918199": "CIKM",
    "S4363608885": "WSDM",
    "S4210176548": "CVPR",
    "S4363607764": "ICCV",
    "S199944782": "TPAMI",
    "S196139623": "Artificial Intelligence",
    "S4210175523": "TNNLS",
    "S4394735545": "TOIS",
    "S30698027": "TKDE",
    "S25538012": "IJCV",
    "S4393919742": "TMLR",
    "S174847851": "IPM",
    "S7407086088": "RecSys",
    "S7407087396": "ICTIR",
    "S7407087796": "SIGIR-AP",
    "S4306418057": "CHIIR",
}
_WINDOW = timedelta(days=365)
_PAGE_SIZE = 200
_IDS_PER_QUERY = 50
_TITLES_PER_QUERY = 25
_NOT_PAPERS = {"paratext", "editorial", "erratum", "retraction", "letter", "peer-review"}
_PREPRINT_SERVERS = re.compile(r"arxiv|corr\b|biorxiv|medrxiv|ssrn|zenodo|preprint", re.I)


def jobs(ctx: Context) -> dict[str, Job]:
    return {"openalex": lambda: _fetch(ctx)}


def _fetch(ctx: Context) -> Batch:
    topics, rules = ctx.settings.topics, ctx.settings.sources
    words = _either([*topics.core_terms, *topics.adjacent_terms, *rules.match_phrases])
    # 先用較寬的條件查回來，再由 TopicFilter 用同一套規則決定。
    words += "".join(
        f" OR (({_either(rule.title)}) AND ({_either(rule.with_)}))"
        for rule in rules.match_combined
    )
    # 指定更早的日期時從那天抓起，用來補抓往年的論文。
    start = min(ctx.today - _WINDOW, ctx.since("openalex"))
    query = (
        f"primary_location.source.id:{'|'.join(VENUES)},from_publication_date:{start},"
        f"title_and_abstract.search:{words}"
    )
    on_topic = TopicFilter(ctx.settings)
    batch = Batch()
    for work in search(ctx.http, ctx.settings, query):
        title, abstract = work.get("title"), abstract_text(work)
        if not title or work.get("type") in _NOT_PAPERS:
            batch.skip("不是論文")
        elif work.get("is_retracted"):
            batch.skip("已撤回")
        elif not on_topic(title, abstract):
            batch.skip("不符合主題詞")
        else:
            batch.records.append(Record(_venue_paper(work, abstract), _short_id(work)))
    try:
        # IPM 等期刊大多沒有摘要，沒有摘要就無法評估。
        paperlists.fill_from_arxiv(ctx, batch)
    except SourceError as exc:
        # 下次會再補，不影響已經抓到的論文。
        log.warning("無法向 arXiv 補摘要：%s", exc)
    return batch


def _either(terms: list[str]) -> str:
    return " OR ".join(f'"{term}"' for term in dict.fromkeys(t.replace("-", " ") for t in terms))


def search(http: Http, settings: Settings, query: str) -> Iterable[dict]:
    """逐頁取回全部結果。沒有金鑰時不能用 cursor 翻頁，因此使用頁碼（上限一萬筆）。"""
    key = settings.secret("OPENALEX_API_KEY")
    page, seen, total = 1, 0, 1
    while seen < total:
        body = http.get(
            API,
            {
                "filter": query,
                "select": FIELDS,
                "sort": "publication_date:desc",
                "per-page": str(_PAGE_SIZE),
                "page": str(page),
            },
            secret_params={"api_key": key} if key else None,
        )
        try:
            data = json.loads(body)
            results, total = data["results"], data["meta"]["count"]
        except (ValueError, KeyError) as exc:
            raise SourceError("OpenAlex 回傳的格式不如預期") from exc
        if not results and seen < total:
            raise SourceError(f"OpenAlex 結果不完整：共 {total} 筆，只取得 {seen} 筆")
        yield from results
        seen += len(results)
        page += 1


def find_works(
    http: Http, settings: Settings, papers: list[Paper], *, by_title: bool = True
) -> dict[int, dict]:
    """替論文找到對應的 OpenAlex 資料，回傳「paper_id → 資料」。

    先用識別碼，找不到再用標題（額度消耗是十倍，可以關閉）。標題必須完全相同，且第一作者姓氏一致。
    """
    found: dict[int, dict] = {}

    def lookup(field: str, keys: dict[str, Paper], key_of) -> None:
        values = list(keys)
        for start in range(0, len(values), _IDS_PER_QUERY):
            query = f"{field}:{'|'.join(values[start : start + _IDS_PER_QUERY])}"
            for work in search(http, settings, query):
                if paper := keys.get(key_of(work)):
                    found.setdefault(paper.id, work)

    lookup("openalex", {p.openalex_id: p for p in papers if p.openalex_id}, _short_id)
    rest = [p for p in papers if p.id not in found]
    dois = {p.doi: p for p in rest if p.doi and not re.search(r"[|,]", p.doi)}
    lookup("doi", dois, lambda w: _bare_doi(w.get("doi")))
    rest = [p for p in rest if p.id not in found]
    arxiv = {f"10.48550/arxiv.{p.arxiv_id}": p for p in rest if p.arxiv_id}
    lookup("doi", arxiv, lambda w: _bare_doi(w.get("doi")))

    rest = [p for p in rest if p.id not in found and p.authors and by_title]
    for start in range(0, len(rest), _TITLES_PER_QUERY):
        group = {title_key(p.title): p for p in rest[start : start + _TITLES_PER_QUERY]}
        phrases = " OR ".join(f'"{_plain(p.title)}"' for p in group.values())
        # 同名資料可能有多筆，優先採用有正式發表紀錄的一筆。
        works = sorted(
            search(http, settings, f"title.search:{phrases}"),
            key=lambda w: publication(w) is None,
        )
        for work in works:
            paper = group.get(title_key(work.get("title") or ""))
            if paper and _first_author(work) == author_key(paper.authors[0]):
                found.setdefault(paper.id, work)
    return found


def details(work: dict) -> dict[str, object]:
    """可補進既有論文的欄位。不含標題與作者，避免改動已核對的資料。"""
    values: dict[str, object] = {
        "openalex_id": _short_id(work),
        "arxiv_id": _arxiv_id(work),
        "doi": work.get("doi"),
        "abstract": abstract_text(work),
        "citations": work.get("cited_by_count"),
        "pdf_url": pdf_url(work),
    }
    if source := publication(work):
        name = VENUES.get(_tail(source.get("id")), source["display_name"])
        year = work.get("publication_year")
        values |= {
            "pub_status": PubStatus.PUBLISHED,
            "venue": f"{name} {year}" if year else name,
            "year": year,
            "published_at": _date(work),
            "pub_evidence": f"OpenAlex：{source['display_name']}",
        }
    return values


def publication(work: dict) -> dict | None:
    """回傳正式發表的會議或期刊。只有預印本或典藏庫時回傳 None。"""
    primary = work.get("primary_location") or {}
    for location in [primary, *(work.get("locations") or [])]:
        source = location.get("source") or {}
        name = source.get("display_name") or ""
        if _tail(source.get("id")) in VENUES:
            return source
        if (
            source.get("type") in ("conference", "journal")
            and location.get("version") == "publishedVersion"
            and name
            and not _PREPRINT_SERVERS.search(name)
        ):
            return source
    return None


def pdf_url(work: dict) -> str | None:
    best = work.get("best_oa_location") or {}
    for location in [best, *(work.get("locations") or [])]:
        if location.get("is_oa") and location.get("pdf_url"):
            return location["pdf_url"]
    return None


def abstract_text(work: dict) -> str | None:
    index = work.get("abstract_inverted_index")
    if not index:
        return None
    words = sorted((place, word) for word, places in index.items() for place in places)
    return " ".join(word for _, word in words)


def _venue_paper(work: dict, abstract: str | None) -> Paper:
    location = work["primary_location"]
    source = location["source"]
    year = work.get("publication_year")
    name = VENUES[_tail(source["id"])]
    return Paper(
        title=work["title"],
        abstract=abstract,
        authors=[a["author"]["display_name"] for a in work.get("authorships") or []],
        doi=work.get("doi"),
        arxiv_id=_arxiv_id(work),
        openalex_id=_short_id(work),
        venue=f"{name} {year}" if year else name,
        year=year,
        published_at=_date(work),
        pub_status=PubStatus.PUBLISHED,
        pub_evidence=f"OpenAlex：{source['display_name']}",
        landing_url=location.get("landing_page_url") or work.get("doi"),
        pdf_url=pdf_url(work),
        citations=work.get("cited_by_count"),
    )


def _tail(url: str | None) -> str:
    return (url or "").rsplit("/", 1)[-1]


def _short_id(work: dict) -> str:
    return _tail(work["id"])


def _bare_doi(url: str | None) -> str:
    return re.sub(r"^https?://doi\.org/", "", url or "", flags=re.I).lower()


def _arxiv_id(work: dict) -> str | None:
    if value := (work.get("ids") or {}).get("arxiv"):
        return value
    for location in work.get("locations") or []:
        if "arxiv.org/abs/" in (location.get("landing_page_url") or ""):
            return location["landing_page_url"]
    return None


def _date(work: dict) -> date | None:
    value = work.get("publication_date")
    return date.fromisoformat(value) if value else None


def _first_author(work: dict) -> str:
    authors = work.get("authorships") or []
    return author_key(authors[0]["author"]["display_name"]) if authors else ""


def _plain(title: str) -> str:
    # 逗號、冒號、直線等在篩選語法中有特殊意義，只留文字。
    return " ".join(re.sub(r"[^\w\s]|_", " ", title).split())
