"""M1 來源：抓取論文、判斷發表狀態、補資料與取得全文。"""

from __future__ import annotations

import json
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
from autolit.sources import acl, arxiv, eccv, fulltext, jmlr, openalex, paperlists
from autolit.sources.base import Batch, Context, Source
from autolit.sources.http import Http, SourceError, prune_cache

# 新增來源：寫好 jobs(ctx) 後在這裡登記。
SOURCES: dict[str, Source] = {
    "arxiv": arxiv.jobs,
    "acl": acl.jobs,
    "paperlists": paperlists.jobs,
    "openalex": openalex.jobs,
    "jmlr": jmlr.jobs,
    "eccv": eccv.jobs,
}
# 與上次抓取重疊的天數，涵蓋較晚才公開的投稿。
_OVERLAP = timedelta(days=3)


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
        prune_cache(cache_dir)

        def start_date(job: str) -> date:
            default = today - timedelta(days=settings.sources.since_days)
            last = state.last_success(job)
            return since or (min(default, last - _OVERLAP) if last else default)

        jobs = _select(Context(settings, http, start_date, today), sources, report)
        for name, job in jobs.items():
            try:
                batch = job()
                _store(db, name.partition(":")[0], batch, report)
            except Exception as exc:  # 單一來源的任何問題都不能中斷其他來源。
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


def _store(db: Database, source: str, batch: Batch, report: FetchReport) -> None:
    """整批一起寫入。中途失敗時全部還原，下次重跑即可。"""
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    with db.tx():
        for record in batch.records:
            _, outcome = upsert_paper(
                db, record.paper, source=source, external_id=record.external_id, raw=record.raw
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
    """回傳合法免費全文的純文字。沒有免費版時回傳 None；暫時失敗則丟出例外。"""
    paper = get_paper(db, paper_id)
    if paper is None:
        raise ValueError(f"沒有編號 {paper_id} 的論文")
    with Http(settings.data_dir / "cache" / "http") as http:
        tried = fulltext.candidates(paper)
        text = fulltext.read(http, settings, tried)
        if text or paper.arxiv_id:
            return text
        # 會議名單常常只有 OpenReview 連結。先補資料，再試新找到的公開版本。
        _enrich(db, settings, http, [paper_id])
        paper = get_paper(db, paper_id) or paper
        work = openalex.find_works(http, settings, [paper]).get(paper_id)
        urls = fulltext.candidates(paper)
        if work and (url := openalex.pdf_url(work)):
            urls += fulltext.candidates(paper.model_copy(update={"pdf_url": url}))
        return fulltext.read(http, settings, [u for u in dict.fromkeys(urls) if u not in tried])


__all__ = ["SOURCES", "SourceError", "enrich", "fetch", "get_fulltext"]
