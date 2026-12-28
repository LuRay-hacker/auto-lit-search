"""來源的共同介面。新增來源時，寫一個 jobs(ctx) 並登記到 registry。"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from autolit.core import Paper, Settings
from autolit.sources.http import Http


@dataclass(frozen=True)
class Record:
    """一筆符合主題且可收錄的論文。"""

    paper: Paper
    external_id: str
    raw: dict | None = None


@dataclass
class Batch:
    """一項工作的結果。skipped 記錄略過的原因與篇數。

    undecided 代表名單上只有投稿，還沒有任何錄取結果。
    """

    records: list[Record] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    undecided: bool = False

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
    """決定一篇論文要不要收。寧可多收，相關度由篩選模組判斷。

    標題或摘要出現任一詞組，或符合任一組「同時出現」的規則就算符合。雲端與電腦共用。
    """

    def __init__(self, settings: Settings) -> None:
        topics, rules = settings.topics, settings.sources
        self._phrases = _patterns(
            [*topics.core_terms, *topics.adjacent_terms, *rules.match_phrases]
        )
        self._combined = [
            (_patterns(rule.title), _patterns(rule.with_), _patterns(rule.without))
            for rule in rules.match_combined
        ]

    def __call__(self, title: str | None, *others: str | None) -> bool:
        title = title or ""
        text = "\n".join(t for t in (title, *others) if t)
        return _any(self._phrases, text) or any(
            _any(wanted, title) and _any(context, text) and not _any(unwanted, title)
            for wanted, context, unwanted in self._combined
        )


def _any(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _patterns(terms: list[str]) -> list[re.Pattern[str]]:
    found = []
    for term in dict.fromkeys(terms):
        words = [re.escape(word) for word in re.split(r"[\s-]+", term.strip()) if word]
        if not words:
            continue
        body = r"[\s\-‐‑–]+".join(words) + "s?"
        if len(words) == 1 and any(c.isupper() for c in term[1:]):
            # 縮寫區分大小寫：接受 LightRAG、RAGs，不接受 DRAG、fragment。
            found.append(re.compile(rf"(?<![A-Z]){body}(?![A-Za-z])"))
        else:
            found.append(re.compile(rf"\b{body}\b", re.I))
    return found


def editions(names: list[str], today: date, separator: str = "") -> list[str]:
    """會議名稱加上年份。已寫明年份的照用。

    年初前一年的名單可能還沒齊，年底隔年的名單可能已公開，所以各多看一年。
    """
    years = [today.year, today.year - 1, *([today.year + 1] if today.month >= 11 else [])]
    found = []
    for name in names:
        if re.search(r"\d{4}$", name):
            found.append(name)
        else:
            found += [f"{name}{separator}{year}" for year in years]
    return list(dict.fromkeys(found))
