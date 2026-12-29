"""執行紀錄：留下流程每一步、每次呼叫模型的內容，給網頁的「執行紀錄」看。

存在 data/activity/ 的檔案裡，不進資料庫，也不進備份：
- <日期>/events.jsonl：小事件，每行一筆。
- <日期>/calls/<編號>.json.gz：一次呼叫的完整內容與回覆。
- topic.json：主題與子題的向量，網頁用來算每篇論文和主題有多接近。

紀錄只供觀看。任何寫入失敗都只寫 log，不能影響流程。
"""

from __future__ import annotations

import base64
import gzip
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from autolit.core.db import Database

log = logging.getLogger("autolit.activity")
KEEP_DAYS = 30
MAX_BYTES = 200 * 1024 * 1024
EVENTS = "events.jsonl"
_CALL_FILE = re.compile(r"[0-9a-f]{32}\.json\.gz")
_write_lock = threading.Lock()
# 已寫過的主題，不必每次重寫。
_topics: dict[Path, str] = {}

_SECRETS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[已遮蔽的 email]"),
    (
        re.compile(
            r"\b(?:sk|pk|rk)-[\w-]{16,}|\bgh[pousr]_\w{20,}|\bgithub_pat_\w{20,}|\bAIza[\w-]{30,}"
            r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bxox[a-z]-[\w-]{10,}"
            r"|\bya29\.[\w-]{20,}|\bhf_\w{20,}|\beyJ[\w-]{10,}\.[\w-]{10,}(?:\.[\w-]*)?"
        ),
        "[已遮蔽的金鑰]",
    ),
    (re.compile(r"(?i)\bbearer\s+[\w.~+/-]{16,}=*"), "[已遮蔽的金鑰]"),
    (
        re.compile(
            r"(?i)\b((?:account|org(?:anization)?|user|session)[_ -]?id|api[_ -]?key"
            r"|(?:access|refresh|id)[_ -]?token|client[_ -]?secret|password)(\"?\s*[:=]\s*\"?)[\w.~+/@-]{6,}"
        ),
        r"\1\2[已遮蔽]",
    ),
    # 使用者資料夾的路徑含有帳號名稱。
    (re.compile(r"(?i)((?:\b[a-z]:|(?<!\w)/[a-z])[\\/]+users[\\/]+)[^\\/\s\"']+"), r"\1[已遮蔽]"),
]


def _quietly[**P, R](action: Callable[P, R]) -> Callable[P, R | None]:
    """紀錄失敗時只寫 log。"""

    @wraps(action)
    def run(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return action(*args, **kwargs)
        except Exception:
            log.warning("執行紀錄沒有寫成功", exc_info=True)
            return None

    return run


def folder_of(db: Database) -> Path | None:
    """記憶體中的資料庫沒有資料夾，不留紀錄。"""
    return db.path.parent / "activity" if db.path else None


def redact(text: str, private: Iterable[str] = ()) -> str:
    """遮蔽登入資訊與使用者自己寫的文字。"""
    for words in private:
        text = text.replace(words, "[已遮蔽的個人備註]")
    for pattern, mask in _SECRETS:
        text = pattern.sub(mask, text)
    return text


def _clean(value: Any, private: Iterable[str]) -> Any:
    if isinstance(value, str):
        return redact(value, private)
    if isinstance(value, dict):
        return {key: _clean(item, private) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item, private) for item in value]
    return value


def _private(db: Database) -> list[str]:
    """使用者自己寫的備註。目前不會交給模型，這裡再多擋一層。"""
    rows = db.all(
        "SELECT note AS text FROM feedback WHERE rater = 'user' AND length(trim(note)) >= 4 "
        # 較短的理由是頁面上的固定選項，不是使用者寫的。
        "UNION SELECT reason FROM feedback WHERE rater = 'user' AND length(trim(reason)) >= 6 "
        "UNION SELECT user_note FROM proposals WHERE length(trim(user_note)) >= 4"
    )
    found = {row["text"].strip() for row in rows}
    # 資料放進提示時是 JSON，換行與引號的寫法不同。
    found |= {json.dumps(text, ensure_ascii=False)[1:-1] for text in found}
    return sorted(found, key=len, reverse=True)


@_quietly
def record(folder: Path | None, event: str, **fields: Any) -> None:
    """加上一筆事件。網頁可能同時在讀，所以一次寫入完整的一行。"""
    if folder is None:
        return
    now = datetime.now(UTC)
    entry = {"at": now.isoformat(timespec="milliseconds"), "event": event, **fields}
    # 換行放在前面，上次寫到一半的殘行才不會弄壞這一筆。
    line = "\n" + json.dumps(entry, ensure_ascii=False)
    day = folder / f"{now.astimezone():%Y-%m-%d}"
    with _write_lock:
        day.mkdir(parents=True, exist_ok=True)
        with open(day / EVENTS, "ab", buffering=0) as handle:
            handle.write(line.encode())


def plan(db: Database, purpose: str, papers: Iterable[int]) -> None:
    """接下來要交給模型的論文，用來顯示第幾篇、共幾篇。"""
    if papers := list(papers):
        record(folder_of(db), "plan", purpose=purpose, papers=papers)


@dataclass
class Call:
    """一次模型呼叫的紀錄。"""

    folder: Path | None
    provider: str
    model: str
    purpose: str
    papers: list[int]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def start(self) -> None:
        self._note("start", self.model)

    def end(
        self,
        db: Database,
        *,
        prompt: str,
        reply: dict[str, Any] | None,
        error: str | None,
        seconds: float,
        model: str,
    ) -> None:
        self._note(
            "end",
            model,
            ok=error is None,
            seconds=round(seconds, 1),
            error=redact(error)[:500] if error else None,
        )
        self._save(db, prompt, reply)

    def _note(self, state: str, model: str, **fields: Any) -> None:
        record(
            self.folder, "call", id=self.id, state=state, provider=self.provider, model=model,
            purpose=self.purpose, papers=self.papers, **fields,
        )  # fmt: skip

    @_quietly
    def _save(self, db: Database, prompt: str, reply: dict[str, Any] | None) -> None:
        if self.folder is None:
            return
        private = _private(db)
        content = {"prompt": redact(prompt, private), "reply": _clean(reply, private)}
        calls = self.folder / f"{datetime.now():%Y-%m-%d}" / "calls"
        calls.mkdir(parents=True, exist_ok=True)
        data = gzip.compress(json.dumps(content, ensure_ascii=False).encode(), 6)
        _replace(calls / f"{self.id}.json.gz", data)


def _replace(path: Path, data: bytes) -> None:
    """先寫到暫存檔再換名，讀的人不會讀到一半。"""
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


@_quietly
def save_topic(
    folder: Path, *, model: str, description: str, terms: list[str], vectors: np.ndarray
) -> None:
    """記下主題與子題的向量，第一列是整體描述。內容沒變時不重寫。"""
    key = json.dumps([model, description, terms], ensure_ascii=False)
    if _topics.get(folder) == key and (folder / "topic.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    content = {
        "model": model,
        "description": description,
        "terms": terms,
        "vectors": base64.b64encode(vectors.astype("<f4").tobytes()).decode(),
    }
    _replace(folder / "topic.json", json.dumps(content, ensure_ascii=False).encode())
    _topics[folder] = key


@_quietly
def prune(folder: Path, *, today: date | None = None) -> None:
    """刪除太舊的紀錄；總量超過上限時從最舊的一天刪起。只動自己建立的檔案，當天的一律保留。"""
    today = today or datetime.now().date()
    days = {}
    for path in folder.iterdir() if folder.is_dir() else ():
        try:
            day = date.fromisoformat(path.name)
        except ValueError:
            continue
        if path.is_dir() and not path.is_symlink() and not path.is_junction():
            days[day] = path
    sizes = {day: sum(p.stat().st_size for p in _files(path)) for day, path in days.items()}
    total = sum(sizes.values())
    for day in sorted(days):
        old = day <= today - timedelta(days=KEEP_DAYS)
        if day >= today or not (old or total > MAX_BYTES):
            break
        for path in _files(days[day]):
            path.unlink(missing_ok=True)
        total -= sizes[day]
        # 裡面有別的檔案時就留著資料夾。
        for leftover in (days[day] / "calls", days[day]):
            if leftover.is_dir() and not any(leftover.iterdir()):
                leftover.rmdir()


def _files(day: Path) -> list[Path]:
    calls = day / "calls"
    found = [day / EVENTS] if (day / EVENTS).is_file() else []
    if calls.is_dir() and not calls.is_symlink() and not calls.is_junction():
        found += [
            path
            for path in calls.iterdir()
            if _CALL_FILE.fullmatch(path.name.split(".gz")[0] + ".gz") and path.is_file()
        ]
    return found
