"""M1 來源：抓取論文、判斷發表狀態、補資料與取得全文。"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta

from autolit.core import (
    Database,
    FetchReport,
    Paper,
    Settings,
    get_paper,
    get_papers,
    upsert_paper,
)
from autolit.core.text import author_key, title_key
from autolit.sources import (
    acl,
    arxiv,
    eccv,
    ecir,
    fulltext,
    jmlr,
    manual,
    openalex,
    paperlists,
    proceedings,
    shelf,
)
from autolit.sources.base import Batch, Context, Record, Source
from autolit.sources.http import Http, NotFound, SourceError, prune_cache

log = logging.getLogger("autolit.sources")
# 新增來源：寫好 jobs(ctx) 後在這裡登記。
SOURCES: dict[str, Source] = {
    "arxiv": arxiv.jobs,
    "acl": acl.jobs,
    "paperlists": paperlists.jobs,
    "openalex": openalex.jobs,
    "jmlr": jmlr.jobs,
    "eccv": eccv.jobs,
    "ecir": ecir.jobs,
}
# 與上次抓取重疊的天數，涵蓋較晚才公開的投稿。
_OVERLAP = timedelta(days=3)
_JOURNALS = ("acl:tacl", "acl:cl", "jmlr")


def fetch(
    db: Database,
    settings: Settings,
    *,
    since: date | None = None,
    sources: list[str] | None = None,
) -> FetchReport:
    """抓取論文並寫入資料庫。單一來源失敗時記在 errors，其他來源繼續。

    sources 可以是來源名稱（paperlists）或單項工作（paperlists:icml2026）。
    沒有指定 since 時，從上次成功的日期接續，因此漏跑幾週也不會缺論文。
    """
    today = date.today()
    state = _State(settings)
    report = FetchReport()
    cache_dir = settings.data_dir / "cache" / "http"
    with Http(cache_dir) as http:
        try:
            shelf.move_cached(db, settings, http)
        except Exception:
            # 只影響檔案整理。清理時會略過 PDF，不會遺失。
            log.exception("無法整理下載過的 PDF")
        prune_cache(cache_dir)

        def start_date(job: str) -> date:
            default = today - timedelta(days=settings.sources.since_days)
            last = state.last_success(job)
            return since or (min(default, last - _OVERLAP) if last else default)

        jobs = _select(Context(settings, http, start_date, today), sources, report)
        for name, job in jobs.items():
            try:
                batch = job()
                announced = _announced(db, name, batch, first=state.last_success(name) is None)
                _store(db, name.partition(":")[0], batch, report, announced=announced)
            except Exception as exc:  # 單一來源的任何問題都不能中斷其他來源。
                if isinstance(exc, NotFound):
                    _note_missing(db, name)
                report.errors[name] = str(exc) or type(exc).__name__
                continue
            report.by_source[name] = len(batch.records)
            # 手動指定日期時可能只涵蓋一小段，不更新接續點。
            if since is None:
                state.mark(name, today)
    return report


def _select(ctx: Context, wanted: list[str] | None, report: FetchReport) -> dict:
    available = {name: job for source in SOURCES.values() for name, job in source(ctx).items()}
    if not wanted:
        return available
    chosen = {}
    for item in wanted:
        matches = {n: j for n, j in available.items() if item in (n, n.partition(":")[0])}
        if not matches:
            report.errors[item] = f"沒有這個來源。可用：{'、'.join(available)}"
        chosen.update(matches)
    return chosen


def _note_missing(db: Database, job: str) -> None:
    """記下這份名單查過了，但還沒公開錄取結果。"""
    db.execute("INSERT OR IGNORE INTO list_checks (job) VALUES (?)", (job,))


def _announced(db: Database, job: str, batch: Batch, *, first: bool) -> bool:
    """這份名單是不是剛公布。

    之前查過、當時還沒公開或只有投稿，才能確定是剛公布。新增來源或會議時第一次抓到的不算。
    """
    if batch.undecided:
        _note_missing(db, job)
    if not batch.records:
        return False
    db.execute(
        "UPDATE list_checks SET released_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') "
        "WHERE job = ? AND released_at IS NULL",
        (job,),
    )
    # 名單可能分幾次補齊，公布後兩週內的都算。
    released = db.one(
        "SELECT released_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-14 days') "
        "FROM list_checks WHERE job = ?",
        (job,),
    )
    # 期刊整年陸續刊登，抓過之後才出現的都是新的。
    return bool(released and released[0]) or (not first and job.startswith(_JOURNALS))


def _known_venues(db: Database) -> set[str]:
    """其他來源早就收錄過名單的會議。只有零星幾篇的不算。"""
    rows = db.all(
        "SELECT venue FROM papers WHERE pub_status = 'published' AND venue IS NOT NULL "
        "AND created_at < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-14 days') "
        "GROUP BY venue HAVING count(*) >= 10"
    )
    return {row["venue"] for row in rows}


def _store(
    db: Database,
    source: str,
    batch: Batch,
    report: FetchReport,
    *,
    announced: bool = False,
    seen: date | None = None,
) -> None:
    """整批一起寫入。中途失敗時全部還原，下次重跑即可。"""
    known = _known_venues(db) if announced else set()
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    with db.tx():
        for record in batch.records:
            _, outcome = upsert_paper(
                db,
                record.paper,
                source=source,
                external_id=record.external_id,
                raw=record.raw,
                announced=announced and record.paper.venue not in known,
                seen=seen,
            )
            counts[outcome] += 1
    skipped = sum(batch.skipped.values())
    report.fetched += len(batch.records) + skipped
    report.skipped += skipped
    report.inserted += counts["inserted"]
    report.updated += counts["updated"]


class _State:
    """各項工作上次成功的日期，存在 data/cache/，刪除後只會退回預設天數。"""

    def __init__(self, settings: Settings) -> None:
        self._path = settings.data_dir / "cache" / "fetch_state.json"

    def _read(self) -> dict[str, str]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def jobs(self) -> list[str]:
        return list(self._read())

    def last_success(self, job: str) -> date | None:
        value = self._read().get(job)
        return datetime.fromisoformat(value).date() if value else None

    def mark(self, job: str, day: date) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({**self._read(), job: day.isoformat()}, indent=2), encoding="utf-8"
        )
        temp.replace(self._path)


def enrich(db: Database, settings: Settings, paper_ids: list[int]) -> int:
    """用 OpenAlex 補上引用數、發表狀態、識別碼與公開 PDF，回傳有更新的篇數。

    重複論文可能因此合併，編號較大的一筆會消失，呼叫端應重新讀取。
    """
    with Http(settings.data_dir / "cache" / "http") as http:
        return _enrich(db, settings, http, paper_ids)


def recheck_withdrawn(db: Database, settings: Settings) -> None:
    """重新核對所有推薦過的 arXiv 論文，發現後來才撤回的。連不上時丟出 SourceError。"""
    rows = db.all(
        "SELECT DISTINCT p.arxiv_id FROM papers p JOIN recommendations r ON r.paper_id = p.id "
        "WHERE p.arxiv_id IS NOT NULL AND p.pub_status <> 'published' ORDER BY p.arxiv_id"
    )
    with Http(settings.data_dir / "cache" / "http") as http:
        records = arxiv.lookup(http, [row["arxiv_id"] for row in rows])
    for record in records:
        upsert_paper(
            db, record.paper, source="arxiv", external_id=record.external_id, raw=record.raw
        )


def retracted(settings: Settings, papers: list[Paper]) -> set[int]:
    """OpenAlex 標示已撤稿的論文。只用識別碼查，沒有識別碼或沒收錄的查不到。連不上時丟出 SourceError。"""
    with Http(settings.data_dir / "cache" / "http") as http:
        works = openalex.find_works(http, settings, papers, by_title=False)
    return {pid for pid, work in works.items() if work.get("is_retracted")}


def submitted(settings: Settings, since: date, until: date) -> list[Record]:
    """arXiv 設定的分類中，指定日期的全部論文，不套用主題規則。供漏抓檢查使用。"""
    with Http(settings.data_dir / "cache" / "http") as http:
        return arxiv.submitted(http, settings, since, until)


def add_missed(db: Database, records: list[Record]) -> list[tuple[int, bool]]:
    """收錄漏抓檢查找到的 arXiv 論文，依序回傳編號，以及是不是原本沒有的。"""
    saved = [
        upsert_paper(db, r.paper, source="arxiv", external_id=r.external_id, raw=r.raw)
        for r in records
    ]
    return [(paper_id, outcome == "inserted") for paper_id, outcome in saved]


def _enrich(db: Database, settings: Settings, http: Http, paper_ids: list[int]) -> int:
    papers = get_papers(db, dict.fromkeys(paper_ids))
    works = openalex.find_works(http, settings, papers)
    updated = 0
    for paper in papers:
        if paper.id not in works:
            continue
        # 沿用這篇論文原有的來源紀錄寫入，確保更新的是同一筆，不會另外新增。
        row = db.one(
            "SELECT source, external_id, raw FROM paper_sources WHERE paper_id = ? LIMIT 1",
            (paper.id,),
        )
        if row is None:
            continue  # 已在本次併入另一筆
        extra = {k: v for k, v in openalex.details(works[paper.id]).items() if v is not None}
        raw = json.loads(row["raw"]) if row["raw"] else None
        _, outcome = upsert_paper(
            db,
            Paper(title=paper.title, authors=paper.authors, **extra),
            source=row["source"],
            external_id=row["external_id"],
            raw=raw,
        )
        updated += outcome == "updated"
    return updated


def get_fulltext(db: Database, settings: Settings, paper_id: int) -> str | None:
    """回傳合法免費全文的純文字。沒有免費版時回傳 None；暫時失敗則丟出例外。

    使用者自己放進 data/pdf/ 的優先。其次依序試：已知的網址、OpenAlex 的公開版本、會議官方論文集、arXiv 同名論文。
    先問 OpenAlex，因為它會順便補資料，並合併重複的論文。
    """
    paper = get_paper(db, paper_id)
    if paper is None:
        raise ValueError(f"沒有編號 {paper_id} 的論文")
    if text := manual.text_for(db, settings, paper_id):
        return text
    tried: set[str] = set()
    problem: SourceError | None = None
    with Http(settings.data_dir / "cache" / "http") as http:
        for find in (_known, _open_copy, _official, _same_title):
            # 任一管道暫時失敗時先試其他管道，都沒有才回報失敗，避免誤判為沒有全文。
            try:
                paper = get_paper(db, paper_id) or paper
                urls = [u for u in find(db, settings, http, paper) if u not in tried]
                tried.update(urls)
                if text := fulltext.read(http, settings, urls, paper):
                    return text
            except SourceError as exc:
                problem = problem or exc
            if find is _known and paper.arxiv_id:
                break
    if problem:
        raise problem
    return None


def imported(db: Database, settings: Settings) -> set[int]:
    """使用者已放進 PDF、並配對成功的論文。"""
    return {pdf.paper_id for pdf in manual.scan(db, settings) if pdf.paper_id is not None}


def needs_manual_pdf(paper: Paper) -> bool:
    """目前沒有可自動下載的網址，要靠使用者提供 PDF。"""
    return not fulltext.candidates(paper)


def _known(db: Database, settings: Settings, http: Http, paper: Paper) -> list[str]:
    return fulltext.candidates(paper)


def _official(db: Database, settings: Settings, http: Http, paper: Paper) -> list[str]:
    url = proceedings.pdf_url(http, paper)
    return [url] if url else []


def _open_copy(db: Database, settings: Settings, http: Http, paper: Paper) -> list[str]:
    """會議名單常常只有 OpenReview 連結。先補資料，再試新找到的公開版本。"""
    _enrich(db, settings, http, [paper.id])
    paper = get_paper(db, paper.id) or paper
    work = openalex.find_works(http, settings, [paper]).get(paper.id)
    urls = fulltext.candidates(paper)
    if work and (url := openalex.pdf_url(work)):
        urls += fulltext.candidates(paper.model_copy(update={"pdf_url": url}))
    return list(dict.fromkeys(urls))


def _same_title(db: Database, settings: Settings, http: Http, paper: Paper) -> list[str]:
    """OpenAlex 常漏掉預印本與正式版的關聯，直接問 arXiv。標題與第一作者都要相同。"""
    if not paper.authors:
        return []
    for record in arxiv.search(http, paperlists.title_query(paper.title)):
        found = record.paper
        if (
            title_key(found.title) == title_key(paper.title)
            and found.authors
            and author_key(found.authors[0]) == author_key(paper.authors[0])
        ):
            return fulltext.candidates(found)
    return []


__all__ = [
    "SOURCES",
    "SourceError",
    "add_missed",
    "enrich",
    "fetch",
    "get_fulltext",
    "imported",
    "needs_manual_pdf",
    "recheck_withdrawn",
    "retracted",
    "submitted",
]


def rewind(settings: Settings, day: date) -> None:
    """還原較舊的資料庫後，把接續日期退回那一天，之後才會補抓中間的論文。"""
    state = _State(settings)
    for job in state.jobs():
        if state.last_success(job) > day:
            state.mark(job, day)
