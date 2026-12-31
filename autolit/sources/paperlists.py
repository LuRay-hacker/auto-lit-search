"""Paper Copilot 的 paperlists：ICML、NeurIPS、ICLR、COLM 等會議名單。

該專案沒有標示授權，資料只留在本機，不可提交到公開儲存庫。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import timedelta
from functools import partial

from autolit.core import Paper, PubStatus
from autolit.core.text import author_key, title_key
from autolit.sources import arxiv
from autolit.sources.base import Batch, Context, Job, Record, TopicFilter, editions
from autolit.sources.http import DAY, NotFound, SourceError

GITHUB = "https://raw.githubusercontent.com/papercopilot/paperlists/main"
HUGGING_FACE = "https://huggingface.co/datasets/papercopilot/paperlists"
_NAMES = {
    "nips": "NeurIPS", "icml": "ICML", "iclr": "ICLR", "colm": "COLM", "aaai": "AAAI",
    "ijcai": "IJCAI", "kdd": "KDD", "www": "WWW", "cvpr": "CVPR", "iccv": "ICCV", "eccv": "ECCV",
}  # fmt: skip
# 只列出確定代表錄取的狀態。沒見過的狀態一律不收，避免把投稿當成已發表。
_ACCEPTED = re.compile(r"^(accept|poster|spotlight|oral|highlight|award|best paper)", re.I)
_NOT_MAIN = re.compile(r"workshop|tutorial|blog|tiny", re.I)
_TITLES_PER_QUERY = 10


def jobs(ctx: Context) -> dict[str, Job]:
    names = editions(ctx.settings.sources.paperlists, ctx.today)
    return {f"paperlists:{name}": partial(_fetch, ctx, name) for name in names}


def _fetch(ctx: Context, edition: str) -> Batch:
    batch = parse_list(_download(ctx, edition), edition, TopicFilter(ctx.settings))
    fill_from_arxiv(ctx, batch)
    return batch


def _download(ctx: Context, edition: str) -> bytes:
    match = re.fullmatch(r"([a-z_]+?)(\d{4})", edition)
    if not match:
        raise SourceError(f"paperlists 的格式應為「會議代碼加年份」：{edition}")
    path = f"{match.group(1)}/{edition}.json"
    # 尚未公開的名單會得到 NotFound，由執行狀態標示為「尚未公開」。
    body = ctx.http.get(f"{GITHUB}/{path}")
    if not body.startswith(b"version https://git-lfs"):
        return body
    # 大檔在 GitHub 只有指標。兩邊的版本可能不同步，因此用 Hugging Face 自己的指標核對內容。
    try:
        pointer = ctx.http.get(f"{HUGGING_FACE}/raw/main/{path}")
    except NotFound as exc:
        # 名單已公開，只是大檔還沒同步，不能當成尚未公開。
        raise SourceError(f"{edition} 的大檔還沒同步，請稍後再試") from exc
    digest = re.search(rb"oid sha256:([0-9a-f]{64})", pointer)
    if not digest:
        raise SourceError(f"{edition} 的大檔指標格式不如預期")
    expected = digest.group(1).decode()

    def check(data: bytes) -> None:
        if hashlib.sha256(data).hexdigest() != expected:
            raise SourceError(f"{edition} 下載不完整，請稍後再試")

    url = f"{HUGGING_FACE}/resolve/main/{path}"
    return ctx.http.get(url, {"oid": expected}, max_age=None, check=check)


def parse_list(body: bytes, edition: str, on_topic: TopicFilter) -> Batch:
    try:
        rows = json.loads(body)
    except ValueError as exc:
        raise SourceError(f"{edition} 不是有效的 JSON") from exc
    code, year = edition[:-4], int(edition[-4:])
    batch = Batch(undecided=bool(rows))
    for row in rows:
        track, status = row.get("track") or "", row.get("status") or ""
        title, abstract = row.get("title"), row.get("abstract") or None
        if _NOT_MAIN.search(track):
            batch.skip("非主會議")
            continue
        if not _ACCEPTED.search(status) or "reject" in status.lower():
            batch.skip("未錄取或狀態不明")
            continue
        batch.undecided = False
        if not title or not on_topic(title, abstract, row.get("keywords")):
            batch.skip("不符合主題詞")
        else:
            batch.records.append(_record(row, code, year, track, status, title, abstract))
    return batch


def _record(
    row: dict, code: str, year: int, track: str, status: str, title: str, abstract: str | None
) -> Record:
    forum = row.get("openreview_forum") or _forum(row.get("openreview")) or _forum(row.get("site"))
    name = f"{_NAMES.get(code, code.upper())} {year}"
    venue = name if track in ("", "main") else f"{name} {track}"
    paper = Paper(
        title=title,
        abstract=abstract,
        authors=[a.strip() for a in (row.get("author") or "").split(";") if a.strip()],
        doi=row.get("doi") or None,
        arxiv_id=row.get("arxiv") or None,
        venue=venue,
        year=year,
        pub_status=PubStatus.PUBLISHED,
        pub_evidence=f"Paper Copilot 錄取名單：{name}（{status}）",
        landing_url=f"https://openreview.net/forum?id={forum}" if forum else row.get("site"),
        pdf_url=f"https://openreview.net/pdf?id={forum}" if forum else row.get("pdf"),
        code_url=row.get("github") or None,
    )
    external_id = f"{code}{year}:{forum or row.get('id') or title_key(title)}"
    raw = {"track": track, "status": status, "keywords": row.get("keywords") or ""}
    return Record(paper, external_id, raw)


def _forum(url: str | None) -> str | None:
    match = re.search(r"openreview\.net/\w+\?id=([\w-]+)", url or "")
    return match.group(1) if match else None


def fill_from_arxiv(ctx: Context, batch: Batch, *, max_age: timedelta = DAY) -> None:
    """名單沒有作者或摘要時（例如 COLM 2026），用完全相同的標題向 arXiv 補上。

    名單有作者時，第一作者也要相同。
    """
    missing = [r.paper for r in batch.records if not r.paper.abstract or not r.paper.authors]
    for start in range(0, len(missing), _TITLES_PER_QUERY):
        group = missing[start : start + _TITLES_PER_QUERY]
        found = {
            title_key(record.paper.title): record.paper
            for record in arxiv.search(
                ctx.http, " OR ".join(title_query(p.title) for p in group), max_age=max_age
            )
        }
        for paper in group:
            match = found.get(title_key(paper.title))
            if match and _same_author(paper, match):
                paper.abstract = paper.abstract or match.abstract
                paper.authors = paper.authors or match.authors
                paper.arxiv_id = paper.arxiv_id or match.arxiv_id


def _same_author(a: Paper, b: Paper) -> bool:
    if not a.authors or not b.authors:
        return True
    return author_key(a.authors[0]) == author_key(b.authors[0])


def title_query(title: str) -> str:
    words = re.sub(r"[^\w\s]", " ", title).split()
    return f'ti:"{" ".join(words)}"'
