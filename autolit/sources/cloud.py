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
        if last and (today - last).days < interval:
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

    errors 有 arxiv 時，代表雲端缺了日期或太久沒更新，呼叫端應改由電腦直接抓 arXiv。
    """
    now = now or datetime.now(UTC)
    report = FetchReport()
    state = _State(settings)
    with Http(settings.data_dir / "cache" / "http") as http:
        try:
            manifest = _manifest(http, base_url)
        except SourceError as exc:
            report.errors = dict.fromkeys(SOURCES, str(exc))
            return report
        for file in sorted(manifest.files, key=lambda f: f.generated_at):
            if file.name in state.files:
                continue
            try:
                lines = _lines(http, base_url, file)
            except SourceError as exc:
                report.errors[file.name] = str(exc)
                continue
            _store(db, lines, report)
            # 寫入資料庫後才記錄，中斷時下次會重做這個檔案。
            state.add(file)
        state.keep({file.name for file in manifest.files})
    for source in SOURCES:
        if problem := state.gap(source, now.date()):
            report.errors[source] = problem
    return report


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


def _store(db: Database, lines: list[Line], report: FetchReport) -> None:
    for source in SOURCES:
        records = [Record(x.paper, x.external_id, x.raw) for x in lines if x.source == source]
        if records:
            sources._store(db, source, Batch(records), report)
            report.by_source[source] = report.by_source.get(source, 0) + len(records)


class _State:
    """已匯入的檔案，以及各來源連續涵蓋到哪一天。"""

    def __init__(self, settings: Settings) -> None:
        self._path = path = settings.data_dir / "cache" / "cloud_state.json"
        self._local = sources._State(settings)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        self.files: list[str] = data.get("files", [])
        self._until: dict[str, str] = data.get("until", {})
        # 缺了日期的來源與發現日。電腦之後直接抓取成功，才算補齊。
        self._broken: dict[str, str] = data.get("broken", {})

    def add(self, file: DataFile) -> None:
        for source, item in file.sources.items():
            if not item.ok:
                continue
            last = self._until.get(source)
            if last and item.since > date.fromisoformat(last):
                self._broken[source] = item.until.isoformat()
            self._until[source] = max(last or "", item.until.isoformat())
        self.files.append(file.name)
        self._save()

    def keep(self, names: set[str]) -> None:
        self.files = [name for name in self.files if name in names]
        self._save()

    def gap(self, source: str, today: date) -> str | None:
        last = self._until.get(source)
        if not last:
            return "雲端還沒有這個來源的結果"
        if found := self._broken.get(source):
            direct = self._local.last_success(source)
            if not direct or direct < date.fromisoformat(found):
                return "雲端結果中間缺了日期"
        if (today - date.fromisoformat(last)).days > SOURCES[source] + 1:
            return f"雲端自 {last} 起沒有更新，請檢查 GitHub Actions 排程是否停用"
        return None

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_suffix(".tmp")
        data = {"files": self.files, "until": self._until, "broken": self._broken}
        temp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temp.replace(self._path)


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
