"""雲端每日抓取：GitHub Actions 產生結果，電腦開機後取回。

export() 在雲端執行，直接重用 fetch()；fetch_cloud() 在電腦執行。兩邊只透過下列檔案溝通，
放在公開的 GitHub Release，只含 arXiv 與 OpenAlex 的書目資料：

manifest.json  格式版本、產生時間，以及每個檔案的摘要值與各來源涵蓋日期
papers-*.jsonl 每行一筆 {"source", "external_id", "paper", "raw"}。檔案發布後不再改動
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from autolit import sources
from autolit.core import Database, FetchReport, Paper, Settings, load_settings, open_db
from autolit.sources.base import Batch, Record
from autolit.sources.http import Http, SourceError

VERSION = 1
MANIFEST = "manifest.json"
# 來源與抓取間隔天數。OpenAlex 每次都取回近一年的會議論文，不必每天重抓。
SOURCES = {"arxiv": 1, "openalex": 7}
BASE_URL = "https://github.com/LuRay-hacker/auto-lit-search/releases/download/cloud-data"
# 第一次執行，或 manifest 遺失時往前抓的天數。
FIRST_RUN = timedelta(days=30)
# 每次重看最近一週，涵蓋審核較久、較晚才公開的投稿。
OVERLAP = timedelta(days=7)
KEEP = timedelta(days=60)
# OpenAlex 提早這段時間就算到期，排程時間前後浮動時才不會多等一天。
EARLY = timedelta(hours=12)
# arXiv API 每天在美東午夜更新一次：夏季 04:00 UTC（台灣時間 12:00），冬季晚一小時。
# 一律用較早的時間，冬季那一小時只會多抓一次，不會漏掉新的一批。
API_UPDATE_HOUR = 4
# 新的一批會分批進入 API，實測更新後一個多小時仍不完整。雲端等到 08:00 UTC 之後才抓，
# 每次更新只抓一次。用這個界線判斷到期，排程延後多久都不會誤判。
API_COMPLETE_HOUR = 8
_FILE_NAME = re.compile(r"papers-[0-9TZ-]+\.jsonl")


class Coverage(BaseModel):
    """一個來源在這個檔案的結果。ok 為真時，since 到 until 之間沒有遺漏。"""

    ok: bool
    since: date
    until: date
    papers: int = 0
    error: str | None = None


class DataFile(BaseModel):
    name: str
    sha256: str
    generated_at: datetime
    sources: dict[str, Coverage]

    @field_validator("name")
    @classmethod
    def _safe_name(cls, value: str) -> str:
        if not _FILE_NAME.fullmatch(value):
            raise ValueError("檔名不符合約定")
        return value


class Manifest(BaseModel):
    version: int = VERSION
    generated_at: datetime
    files: list[DataFile] = Field(default_factory=list)

    def until(self, source: str) -> date | None:
        """這個來源已成功涵蓋到哪一天。"""
        days = [f.sources[source].until for f in self.files if _ok(f, source)]
        return max(days, default=None)

    def fetched_at(self, source: str) -> datetime | None:
        """這個來源上次抓取成功的時間。"""
        return max((f.generated_at for f in self.files if _ok(f, source)), default=None)


class Line(BaseModel):
    source: str
    external_id: str = Field(min_length=1)
    paper: Paper
    raw: dict | None = None

    @field_validator("source")
    @classmethod
    def _known_source(cls, value: str) -> str:
        if value not in SOURCES:
            raise ValueError("未約定的來源")
        return value


def _ok(file: DataFile, source: str) -> bool:
    return source in file.sources and file.sources[source].ok


# ---- 雲端 ----


def export(folder: Path, *, now: datetime | None = None) -> Manifest | None:
    """抓取到期的來源，在 folder 寫入新檔案與更新後的 manifest。

    folder 裡原有的 manifest.json 是上次的結果。沒有事情要做時回傳 None。
    """
    now = (now or datetime.now(UTC)).replace(microsecond=0)
    today = now.date()
    path = folder / MANIFEST
    old = Manifest.model_validate_json(path.read_bytes()) if path.exists() else None
    if old and old.version != VERSION:
        raise SourceError(f"既有結果是第 {old.version} 版格式")
    lines: list[Line] = []
    coverage: dict[str, Coverage] = {}
    for source, interval in SOURCES.items():
        last = old.until(source) if old else None
        if last and old.fetched_at(source) >= _due_since(source, interval, now):
            continue
        since = last - OVERLAP if last else today - FIRST_RUN
        found, error = _fetch_one(source, since)
        lines += found
        coverage[source] = Coverage(
            ok=error is None, since=since, until=today, papers=len(found), error=error
        )
    if not coverage:
        return None
    if not any(item.ok for item in coverage.values()):
        raise SourceError("；".join(f"{name}：{item.error}" for name, item in coverage.items()))

    body = "".join(line.model_dump_json(exclude_none=True) + "\n" for line in lines).encode()
    name = f"papers-{now:%Y-%m-%dT%H%M%SZ}.jsonl"
    file = DataFile(
        name=name,
        sha256=hashlib.sha256(body).hexdigest(),
        generated_at=now,
        sources=coverage,
    )
    kept = [f for f in old.files if now - f.generated_at <= KEEP] if old else []
    manifest = Manifest(generated_at=now, files=[*kept, file])
    (folder / name).write_bytes(body)
    path.write_bytes((manifest.model_dump_json(indent=1, exclude_none=True) + "\n").encode())
    return manifest


def _due_since(source: str, interval: int, now: datetime) -> datetime:
    """上次成功抓取早於這個時間，就該再抓一次。"""
    if source == "arxiv":
        return _last_at(API_COMPLETE_HOUR, now)
    return now - timedelta(days=interval) + EARLY


def _fetch_one(source: str, since: date) -> tuple[list[Line], str | None]:
    """用全新的暫存資料庫抓一個來源，只讀公開的預設設定。"""
    with tempfile.TemporaryDirectory() as temp:
        settings = load_settings(Path(temp))
        settings.secrets = {}
        with open_db(settings) as db:
            report = sources.fetch(db, settings, since=since, sources=[source])
            if report.errors:
                return [], "；".join(report.errors.values())
            rows = db.all(
                "SELECT s.source, s.external_id, s.raw, p.* FROM paper_sources s "
                "JOIN papers p ON p.id = s.paper_id ORDER BY s.external_id"
            )
            fields = [name for name in Paper.model_fields if name not in ("id", "authors")]
            return [
                Line(
                    source=row["source"],
                    external_id=row["external_id"],
                    raw=json.loads(row["raw"]) if row["raw"] else None,
                    paper=Paper(
                        authors=json.loads(row["authors"]), **{name: row[name] for name in fields}
                    ),
                )
                for row in rows
            ], None


# ---- 電腦 ----


def fetch_cloud(
    db: Database, settings: Settings, *, base_url: str = BASE_URL, now: datetime | None = None
) -> FetchReport:
    """取回尚未匯入的檔案並寫入資料庫。重複執行不會產生重複資料。

    errors 有 arxiv 時，代表雲端缺了日期、太久沒更新，或還沒抓到 arXiv 最近一次更新，
    呼叫端應改由電腦直接抓 arXiv。因此不論幾點開機，都能拿到當時最新的論文。
    """
    now = now or datetime.now(UTC)
    report = FetchReport()
    imported = {row["name"] for row in db.all("SELECT name FROM imported_files")}
    with Http(settings.data_dir / "cache" / "http") as http:
        try:
            manifest = _manifest(http, base_url)
        except SourceError as exc:
            report.errors = dict.fromkeys(SOURCES, str(exc))
            return report
        for file in sorted(manifest.files, key=lambda f: f.generated_at):
            if file.name in imported:
                continue
            try:
                lines = _lines(http, base_url, file)
            except SourceError as exc:
                report.errors[file.name] = str(exc)
                continue
            _store(db, lines, report, file.generated_at.date())
            # 寫入論文後才記錄，中斷時下次會重做這個檔案。
            db.execute("INSERT OR IGNORE INTO imported_files (name) VALUES (?)", (file.name,))
            imported.add(file.name)
    for source in SOURCES:
        if problem := _advance(settings, manifest, imported, source, now.date()):
            report.errors[source] = problem
    done = [f.generated_at for f in manifest.files if f.name in imported and _ok(f, "arxiv")]
    updated = _last_at(API_UPDATE_HOUR, now)
    if "arxiv" not in report.errors and not any(at >= updated for at in done):
        report.errors["arxiv"] = "雲端還沒抓到 arXiv 最近一次更新"
    return report


def _last_at(hour: int, now: datetime) -> datetime:
    """最近一次到達這個整點（UTC）的時間。"""
    moment = now.astimezone(UTC).replace(hour=hour, minute=0, second=0, microsecond=0)
    return moment if moment <= now else moment - timedelta(days=1)


def _manifest(http: Http, base_url: str) -> Manifest:
    body = http.get(f"{base_url}/{MANIFEST}", max_age=timedelta(0))
    try:
        version = json.loads(body)["version"]
        if version != VERSION:
            raise SourceError(f"雲端結果是第 {version} 版格式，請先更新程式")
        return Manifest.model_validate_json(body)
    except (ValueError, KeyError, TypeError) as exc:
        raise SourceError("雲端 manifest 的格式不如預期") from exc


def _lines(http: Http, base_url: str, file: DataFile) -> list[Line]:
    def check(body: bytes) -> None:
        if hashlib.sha256(body).hexdigest() != file.sha256:
            raise SourceError("下載內容與 manifest 不符")

    body = http.get(f"{base_url}/{file.name}", max_age=None, check=check)
    try:
        return [Line.model_validate_json(line) for line in body.split(b"\n") if line]
    except ValidationError as exc:
        raise SourceError("論文資料的格式不如預期") from exc


def _store(db: Database, lines: list[Line], report: FetchReport, seen: date) -> None:
    # 以雲端抓到的日期判斷新舊，電腦很久沒開時才不會把新論文當成舊的。
    for source in SOURCES:
        records = [Record(x.paper, x.external_id, x.raw) for x in lines if x.source == source]
        if records:
            sources._store(db, source, Batch(records), report, seen=seen)
            report.by_source[source] = report.by_source.get(source, 0) + len(records)


def _advance(
    settings: Settings, manifest: Manifest, imported: set[str], source: str, today: date
) -> str | None:
    """依已匯入的檔案推進接續點，回傳仍缺資料的原因。

    與 sources.fetch 共用同一個接續點，而且只推進到沒有遺漏的日期。
    因此改由電腦直接抓取時，會從缺漏開始的地方補起。
    """
    state = sources._State(settings)
    files = sorted((f for f in manifest.files if _ok(f, source)), key=lambda f: f.generated_at)
    last = state.last_success(source)
    if not files and not last:
        return "雲端還沒有這個來源的結果"
    # 第一次使用時，以雲端最早的日期為起點，最早的檔案下載失敗也不會漏掉。
    reached = last or files[0].sources[source].since
    for file in files:
        item = file.sources[source]
        if file.name in imported and item.since <= reached:
            reached = max(reached, item.until)
    if reached != last:
        state.mark(source, reached)
    if (today - reached).days <= SOURCES[source] + 1:
        return None
    if files and files[-1].sources[source].until > reached:
        return f"雲端結果在 {reached} 之後缺了日期"
    return f"雲端自 {reached} 起沒有更新，請檢查 GitHub Actions 排程是否停用"


def main() -> int:
    """供 GitHub Actions 使用：python -m autolit.sources.cloud <資料夾>"""
    manifest = export(Path(sys.argv[1]))
    if manifest is None:
        print("各來源都還沒到下次抓取的日期，這次略過。")
        return 0
    for name, item in manifest.files[-1].sources.items():
        result = f"{item.papers} 篇" if item.ok else f"失敗：{item.error}"
        print(f"{name}（{item.since} 至 {item.until}）：{result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
