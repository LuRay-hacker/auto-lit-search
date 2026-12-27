"""來源的共同介面。新增來源時，寫一個 jobs(ctx) 並登記到 registry。"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from autolit.core import Paper, Settings
from autolit.core.settings import Topics
from autolit.sources.http import Http


@dataclass(frozen=True)
class Record:
    """一筆符合主題且可收錄的論文。"""

    paper: Paper
    external_id: str
    raw: dict | None = None


@dataclass
class Batch:
    """一項工作的結果。skipped 記錄略過的原因與篇數。"""

    records: list[Record] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


@dataclass(frozen=True)
class Context:
    settings: Settings
    http: Http
    # 工作名稱對應的起始日期。只有依日期抓取的來源會用到。
    since: Callable[[str], date]
    today: date


Job = Callable[[], Batch]
# 回傳「工作名稱 → 工作」。每項工作獨立成功或失敗。
Source = Callable[[Context], dict[str, Job]]


class TopicFilter:
    """標題或摘要出現任一主題詞就算符合。寧可多收，相關度由篩選模組判斷。"""

    def __init__(self, topics: Topics) -> None:
        self._phrases: list[re.Pattern[str]] = []
        for term in dict.fromkeys([*topics.core_terms, *topics.adjacent_terms]):
            words = [re.escape(word) for word in re.split(r"[\s-]+", term.strip()) if word]
            if not words:
                continue
            body = r"[\s\-‐‑–]+".join(words) + "s?"
            if len(words) == 1 and any(c.isupper() for c in term[1:]):
                # 縮寫區分大小寫：接受 LightRAG、RAGs，不接受 DRAG、fragment。
                pattern = re.compile(rf"(?<![A-Z]){body}(?![A-Za-z])")
            else:
                pattern = re.compile(rf"\b{body}\b", re.I)
            self._phrases.append(pattern)

    def __call__(self, *texts: str | None) -> bool:
        text = "\n".join(t for t in texts if t)
        return any(pattern.search(text) for pattern in self._phrases)
