"""對外連線：快取、間隔、重試。請求中不放任何個人資料。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

USER_AGENT = "autolit/0.1"
DAY = timedelta(days=1)
_MAX_TRIES = 4
# 等待超過這個秒數通常代表當日額度用完，不在程式中乾等。
_MAX_WAIT = 120.0
_INTERVALS = {
    "export.arxiv.org": 3.1,
    "arxiv.org": 3.1,
    "api.dblp.org": 1.1,
    "api.openalex.org": 1.1,
    "api.semanticscholar.org": 1.1,
    # 官方規定：沒有登記身分時，條件查詢每秒一次。
    "api.crossref.org": 1.1,
    "www.jmlr.org": 1.0,
}
_DEFAULT_INTERVAL = 0.2
# 同一網站連續幾次重試到底仍失敗，就暫停一段時間不再連線，避免整個流程卡住數小時。
_MAX_FAILURES = 2
_PAUSE_SECONDS = 1800.0
# 網站 → （連續失敗次數, 最近失敗時間）。所有連線共用，因為每篇全文會各開一個 Http。
_failures: dict[str, tuple[int, float]] = {}
# 網站 → 上次連線時間。同樣要共用，連續處理多篇時才會遵守網站規定的間隔。
_last: dict[str, float] = {}


class SourceError(RuntimeError):
    """來源暫時無法使用，或回傳的內容不如預期。"""

    code = "network"


class NotFound(SourceError):
    """來源明確表示沒有這份資料。"""


class Denied(SourceError):
    """來源拒絕存取，例如需要付費、登入或人工驗證。不嘗試繞過。"""


class Http:
    """單一連線、依序送出。回應存在 data/cache/，同一查詢在期限內不重送。"""

    def __init__(
        self,
        cache_dir: Path,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sleep = sleep
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(120, connect=20),
            follow_redirects=True,
            transport=transport,
        )

    def __enter__(self) -> Http:
        return self

    def __exit__(self, *_: object) -> None:
        self._client.close()

    def get(
        self,
        url: str,
        params: dict[str, str] | None = None,
        *,
        max_age: timedelta | None = DAY,
        secret_params: dict[str, str] | None = None,
        check: Callable[[bytes], None] | None = None,
        keep: bool = True,
    ) -> bytes:
        """取得內容。max_age 為 None 代表內容不會變，永久使用快取。

        secret_params 不寫入快取，也不出現在錯誤訊息。check 不通過時不存快取。
        keep 為 False 時完全不用快取，適合很大又只看一次的內容。
        """
        if not keep:
            body = self._send(url, {**(params or {}), **(secret_params or {})}, {}).content
            if check:
                check(body)
            return body
        key = hashlib.sha256(json.dumps([url, params or {}], sort_keys=True).encode()).hexdigest()
        body_path = self.cache_dir / f"{key}.bin"
        meta_path = self.cache_dir / f"{key}.json"
        headers: dict[str, str] = {}
        if body_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            age = datetime.now(UTC) - datetime.fromisoformat(meta["fetched_at"])
            if max_age is None or age < max_age:
                os.utime(body_path)
                return body_path.read_bytes()
            if meta.get("etag"):
                headers["If-None-Match"] = meta["etag"]

        response = self._send(url, {**(params or {}), **(secret_params or {})}, headers)
        if response.status_code == 304:
            body = body_path.read_bytes()
        else:
            body = response.content
            if check:
                check(body)
            _write(body_path, body)
        etag = response.headers.get("etag") or headers.get("If-None-Match")
        meta = {"url": url, "etag": etag, "fetched_at": datetime.now(UTC).isoformat()}
        _write(meta_path, json.dumps(meta).encode())
        return body

    def _send(self, url: str, params: dict[str, str], headers: dict[str, str]) -> httpx.Response:
        host = urlsplit(url).netloc
        failures, failed_at = _failures.get(host, (0, 0.0))
        if failures >= _MAX_FAILURES and time.monotonic() - failed_at < _PAUSE_SECONDS:
            raise SourceError(f"{host} 連續連線失敗，暫停連線")
        problem = ""
        # 暫停結束後先試一次，還是不行就繼續暫停。
        tries = 1 if failures >= _MAX_FAILURES else _MAX_TRIES
        for attempt in range(tries):
            gap = _INTERVALS.get(host, _DEFAULT_INTERVAL)
            wait = _last.get(host, -gap) + gap - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            delay = 3.0 * 2**attempt
            try:
                response = self._client.get(url, params=params or None, headers=headers)
            except httpx.HTTPError as exc:
                # 例外訊息可能含完整網址，只留類型。
                problem = type(exc).__name__
            else:
                status = response.status_code
                if status != 429 and status < 500 and status != 403:
                    _failures.pop(host, None)
                if status in (200, 304):
                    return response
                if status in (404, 410):
                    raise NotFound(f"{host} 沒有這份資料（{status}）：{url}")
                # arXiv 用 403 表示連線過於頻繁，屬於暫時失敗。
                if status in (401, 402, 403, 451) and not host.endswith("arxiv.org"):
                    raise Denied(f"{host} 拒絕存取（{status}）")
                problem = f"HTTP {status}"
                if status == 403:
                    break
                if status != 429 and status < 500:
                    raise SourceError(f"{host} 連線失敗：{problem}")
                delay = _retry_after(response) or delay
                if delay > _MAX_WAIT:
                    problem += f"，需等待 {delay:.0f} 秒"
                    break
            finally:
                _last[host] = time.monotonic()
            if attempt < tries - 1:
                self._sleep(delay)
        _failures[host] = (failures + 1, time.monotonic())
        raise SourceError(f"{host} 連線失敗：{problem}")


def prune_cache(cache_dir: Path, *, days: int = 30) -> None:
    """刪除久未使用的快取檔。只處理本模組自己的快取資料夾，不刪 PDF。"""
    limit = time.time() - days * 86400
    for path in cache_dir.glob("*.bin"):
        if path.stat().st_mtime < limit:
            with path.open("rb") as file:
                if b"%PDF-" in file.read(1024):
                    continue
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)


def _write(path: Path, data: bytes) -> None:
    # 先寫暫存檔再改名，中斷時不會留下半份快取。
    temp = path.with_suffix(f"{path.suffix}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except ValueError:
            return None
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
