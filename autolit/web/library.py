"""論文庫：搜尋收錄的所有論文，並說明為什麼沒有推薦。只讀取，不影響推薦。"""

from __future__ import annotations

import calendar
import json
import math
import re
from datetime import date, datetime
from typing import Any, Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, field_validator

from autolit.core import (
    CLASSIC,
    NOT_CLASSIC,
    Database,
    PubStatus,
    Settings,
    excluded_papers,
    get_paper,
    predatory_papers,
    withdrawn_papers,
)
from autolit.core.day import day_of
from autolit.iterate import audit
from autolit.ranking import pipeline
from autolit.ranking.backlog import _MAX_TRIES
from autolit.web import feedback

PAGE_SIZE = 50
PICKS_SIZE = 100
# 經典論文篇數不多，放在同一頁。
CLASSICS_SIZE = 200
# 新穎與延伸空間都達到這個分數才是「優先看」，其中一項較低的是「值得看」。
FIRST_EACH = 9
TIERS = {
    1: ("優先看", f"新穎和延伸空間都有 {FIRST_EACH} 分以上（滿分各 10 分）"),
    2: ("值得看", f"總分達標，但其中一項未滿 {FIRST_EACH} 分"),
}
# 摘要評估標記的主題，依此順序分組。
TOPICS = {
    "retrieval": "檢索",
    "reranking": "重新排序",
    "rag_generation": "檢索增強生成",
    "agentic_search": "代理式搜尋",
    "long_context": "長文本",
    "memory": "記憶",
    "knowledge_graph": "知識圖譜",
    "evaluation": "評估",
    "security": "安全與隱私",
    "multimodal": "多模態",
    "application": "應用",
    "other": "其他主題",
}
# 發表日期的快速選項。
RANGES = {
    "1m": ("近一個月", 1),
    "3m": ("近三個月", 3),
    "6m": ("近半年", 6),
    "1y": ("近一年", 12),
    "3y": ("近三年", 36),
}
SORTS = {
    "new": "發表時間（新到舊）",
    "old": "發表時間（舊到新）",
    "rank": "推薦順序",
    "match": "相關性",
    "topic": "主題",
}
# 顯示給使用者看的 AI 名稱
AIS = {"codex": "ChatGPT", "antigravity": "Gemini", "ollama": "本地模型", "claude": "Claude"}
STAGES = {"prefilter": "初篩", "abstract": "摘要評估", "deep": "全文分析", "select": "最後挑選"}
# 流程記下的淘汰原因，換成一般人看得懂的說法。沒列出的照原文顯示。
_PLAIN = [
    (r"^初篩排名未進前 (\d+)$", r"這次只挑名次最前面的 \1 篇來評估，還沒輪到"),
    (r"^同子題已有足夠候選$", "這次同一個子題已經有足夠的論文要評估，還沒輪到"),
    (r"^摘要排名未進深讀名單$", "依摘要評分後排名較後面，沒有進入讀全文的名單"),
    (r"^深讀排名未進(?:複查|最後)名單$", "評分後排名較後面，沒有進入最後的名單"),
    (r"^(?:深讀)?排名未進前 (\d+)$", r"分數沒有排進前 \1 名"),
    (r"^同主題群已達上限$", "同主題的推薦已達這次的上限"),
    (r"^同團隊已達上限$", "同一個研究團隊的推薦已達這次的上限"),
    (r"^與近 8 週推薦過度相似$", "和近 8 週推薦過的論文幾乎相同"),
    (r"^主題相關度 ([\d.]+)，低於門檻$", r"和主題的相關程度只有 \1 分，低於標準"),
    (r"^依據不足：引句無法在原文中找到$", "AI 引用的句子無法在原文中找到，不採用這次評分"),
    (r"^模型未完成評估$", "AI 沒有完成評估"),
]


def plain(reason: str | None) -> str:
    if not reason:
        return "沒有入選"
    before = "第二個 AI 也評分後，" if reason.startswith("複查後") else ""
    text = reason.removeprefix("複查後")
    if found := re.fullmatch(r"新穎加延伸空間 ([\d.]+) 分，未達每日推薦門檻 ([\d.]+)", text):
        # 無條件捨去到一位小數，才不會看起來已經達到標準。
        score = math.floor(float(found[1]) * 10) / 10
        return f"{before}新穎加延伸空間共 {score:g} 分，未達推薦標準 {found[2]} 分"
    for pattern, words in _PLAIN:
        text = re.sub(pattern, words, text)
    return before + text


# 使用者自己的最新閱讀狀態。
_READING = (
    "SELECT paper_id, reading_state FROM feedback WHERE id IN "
    "(SELECT max(id) FROM feedback WHERE rater = 'user' GROUP BY paper_id) "
    "AND reading_state IS NOT NULL"
)


_DEFAULT_SORT = {"picks": "topic", "pending": "topic", "full": "rank", "classic": "topic"}


class Filters(BaseModel):
    """網址參數。空字串代表不篩選。"""

    model_config = ConfigDict(extra="ignore")

    q: str = ""
    venue: str = ""
    status: Literal["", "preprint", "claimed", "published"] = ""
    since: str = ""
    until: str = ""
    recommended: Literal["", "yes", "no"] = ""
    range: Literal["", "all", "1m", "3m", "6m", "1y", "3y"] = ""
    # 只知道年份、無法確定是否在日期範圍內的論文也列出。
    loose: Literal["", "1"] = ""
    sort: Literal["", "new", "old", "rank", "match", "topic"] = ""
    list: Literal["", "picks", "pending", "old", "classic", "new", "full", "later", "read"] = ""
    # 只看這幾次執行（list 是 full 時使用），以逗號分隔。
    runs: str = Field("", pattern=r"^(\d{1,9}(,\d{1,9}){0,19})?$")
    page: int = 1

    @field_validator("since", "until")
    @classmethod
    def _real_date(cls, value: str) -> str:
        return date.fromisoformat(value).isoformat() if value else ""

    def resolved(self, today: date) -> Filters:
        """快速選項換算成日期。沒有指定排序時，依清單與搜尋詞決定。"""
        change: dict[str, str] = {}
        if self.range:
            months = RANGES[self.range][1] if self.range != "all" else None
            change = {"since": _months_before(today, months) if months else "", "until": ""}
        elif self.since and not self.until:
            # 日期和快速選項相同時，畫面標示那個選項。
            same = [k for k, (_, n) in RANGES.items() if _months_before(today, n) == self.since]
            change = {"range": same[0]} if same else {}
        curated = self.list in ("picks", "pending")
        # 精選只分層級，不把差 1 分當成名次。
        if not self.sort or (curated and self.sort == "rank"):
            change["sort"] = "match" if self.q.strip() else _DEFAULT_SORT.get(self.list, "new")
        return self.model_copy(update=change)


def _months_before(day: date, months: int) -> str:
    """幾個月前的同一天。那個月沒有這一天時，用那個月的最後一天。"""
    year, month = divmod(day.year * 12 + day.month - 1 - months, 12)
    last = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last)).isoformat()


def _fts(text: str) -> str:
    """把輸入轉成 FTS5 查詢。每個詞都加引號，輸入的符號不會被當成語法。"""
    words = [word for word in re.split(r"\s+", text) if re.search(r"\w", word)]
    return " ".join('"' + word.replace('"', '""') + '"*' for word in words)


def _identifiers(text: str) -> dict[str, str]:
    """從編號或網址取出 arXiv 編號與 DOI，找不到時是空字串。版本號（v2）不影響結果。"""
    text = unquote(text.strip())
    if "://" in text:
        text = re.split(r"[?#]", text)[0]
    doi = re.search(r"10\.\d{4,9}/\S+", text)
    arxiv = re.search(
        r"(?i)(?:^|arxiv[:.]|arxiv\.org/\w+/)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]+)?/\d{7})"
        r"(?:v\d+)?(?:\.pdf)?/?$",
        text,
    )
    return {
        "doi": doi.group().rstrip("/.,") if doi else "",
        "arxiv": arxiv.group(1) if arxiv else "",
    }


def full(db: Database, run_ids: list[int]) -> list[int]:
    """這幾次執行達到門檻、只因名額已滿而沒推薦的論文，不重複。之後已推薦的不算。"""
    rows = pipeline.over_limit(db, run_ids)
    return list(dict.fromkeys(row["paper_id"] for row in rows))


def _where(filters: Filters) -> tuple[str, dict[str, Any]]:
    clauses, values = ["1"], filters.model_dump()
    if query := filters.q.strip():
        values |= {"fts": _fts(query), **_identifiers(query)}
        matches = ["p.arxiv_id = :arxiv COLLATE NOCASE", "p.doi = :doi COLLATE NOCASE"]
        if values["fts"]:
            matches.append("p.id IN (SELECT rowid FROM papers_fts WHERE papers_fts MATCH :fts)")
        clauses.append(f"({' OR '.join(matches)})")
    if filters.venue:
        clauses.append("p.venue = :venue")
    if filters.status:
        clauses.append("p.pub_status = :status")
    dates = []
    if filters.since:
        dates.append("coalesce(p.published_at, p.year || :first) >= :since")
    if filters.until:
        dates.append(
            "coalesce(p.published_at, min(p.year || :last, substr(p.created_at, 1, 10))) <= :until"
        )
    if dates:
        clauses.append(f"({' AND '.join(dates)})")
        # 只知道年份時，整年都在範圍內才列出。loose 則是只要有重疊就列出。
        # 收錄時就已發表，所以那一年最晚只到收錄日。
        whole = ("-01-01", "-12-31")
        values["first"], values["last"] = reversed(whole) if filters.loose else whole
    if filters.recommended:
        exists = "EXISTS (SELECT 1 FROM recommendations r WHERE r.paper_id = p.id)"
        clauses.append(exists if filters.recommended == "yes" else f"NOT {exists}")
    if filters.list in ("picks", "pending", "old"):
        clauses.append(f"p.backlog = 1 AND {NOT_CLASSIC}")
    elif filters.list == "classic":
        clauses.append(f"NOT ({NOT_CLASSIC})")
    elif filters.list == "new":
        clauses.append("p.backlog = 0")
    elif filters.list == "full":
        clauses.append("p.id IN (SELECT value FROM json_each(:full))")
    elif filters.list:
        clauses.append(f"p.id IN (SELECT paper_id FROM ({_READING}) WHERE reading_state = :list)")
    return " AND ".join(clauses), values


# 每篇論文採用的摘要評估：主分析模型的最新結果，沒有才用其他模型。
_EVALUATED = """
    papers p LEFT JOIN evaluations e ON e.id = (
        SELECT id FROM evaluations WHERE paper_id = p.id AND stage = 'abstract'
        ORDER BY provider = :primary DESC, id DESC LIMIT 1
    )
"""
_SCORE = "json_extract(e.result, '$.novelty') + json_extract(e.result, '$.extension')"
_RELEVANCE = "json_extract(e.result, '$.relevance')"
# 精選與等待確認共用的條件，要和 ranking.backlog.to_judge 一致。已撤回、審核員判定要避開的和已讀的不列入。
_CURATED = f"""
    json_extract(e.result, '$.grounded') AND {_SCORE} >= :pick_score
    AND {_RELEVANCE} >= :min_relevance
    AND p.id NOT IN (SELECT value FROM json_each(:excluded))
    AND p.id NOT IN (SELECT paper_id FROM ({_READING}) WHERE reading_state = 'read')
"""
# 使用者自己有判斷時，以使用者為準。
_JUDGED = {
    "picks": "p.id IN (SELECT paper_id FROM latest_feedback WHERE worth_reading = 1)",
    "pending": "p.id NOT IN (SELECT paper_id FROM latest_feedback WHERE worth_reading IS NOT NULL)",
}
_TIER = (
    f"iif(min(json_extract(e.result, '$.novelty'), json_extract(e.result, '$.extension')) "
    f">= {FIRST_EACH}, 1, 2)"
)
_TOPIC = (
    f"coalesce((SELECT key FROM json_each('{json.dumps(list(TOPICS))}') "
    "WHERE value = json_extract(e.result, '$.topic')), 99)"
)
# 只知道年份的，排在那一年的最後。
_NEWEST = "coalesce(p.published_at, p.year || '-00') DESC, p.id DESC"


_PLACE = (
    "(SELECT json_extract(s.raw, '$.place') FROM paper_sources s "
    f"WHERE s.source = '{CLASSIC}' AND s.paper_id = p.id)"
)


def _order(filters: Filters, has_words: bool) -> str:
    """還沒評估的論文沒有分數，一律排在後面。"""
    if filters.list == "classic" and filters.sort == "topic":
        return _PLACE
    if filters.sort == "old":
        return "coalesce(p.published_at, p.year || '-99'), p.id"
    if filters.sort == "topic":
        return f"e.id IS NULL, {_TOPIC}, {_NEWEST}"
    if filters.sort == "rank":
        return f"{_SCORE} DESC NULLS LAST, {_RELEVANCE} DESC, {_NEWEST}"
    if filters.sort == "match" and has_words:
        # 標題比摘要重要。用編號查到的論文排最前面。
        return (
            "(SELECT bm25(papers_fts, 5.0, 1.0) FROM papers_fts "
            f"WHERE papers_fts MATCH :fts AND rowid = p.id) ASC NULLS FIRST, {_NEWEST}"
        )
    if filters.sort == "match":
        return f"{_RELEVANCE} DESC NULLS LAST, {_SCORE} DESC, {_NEWEST}"
    return _NEWEST


def search(db: Database, filters: Filters, settings: Settings) -> dict[str, Any]:
    """filters 必須先經過 resolved()。"""
    withdrawn = withdrawn_papers(db)
    left_out = []
    if filters.list == "full":
        # 沒有指定執行時，列出所有執行的。
        runs = [int(run) for run in filters.runs.split(",") if run] or [
            row["id"] for row in db.all("SELECT id FROM runs WHERE kind = 'recommend'")
        ]
        left_out = full(db, runs)

    def where(change: dict[str, str] | None = None) -> tuple[str, dict[str, Any]]:
        clause, values = _where(filters.model_copy(update=change or {}))
        if filters.list in _JUDGED:
            clause += f" AND {_CURATED} AND {_JUDGED[filters.list]}"
        return clause, {
            **values,
            "primary": settings.llm.primary,
            "min_relevance": settings.funnel.min_relevance,
            "pick_score": settings.backlog.min_quality,
            "excluded": json.dumps(sorted(excluded_papers(db))),
            "full": json.dumps(left_out),
        }

    def count(change: dict[str, str] | None = None) -> int:
        clause, values = where(change)
        return db.one(f"SELECT count(*) FROM {_EVALUATED} WHERE {clause}", values)[0]

    clause, values = where()
    total = count()
    size = PICKS_SIZE if filters.list in _JUDGED else PAGE_SIZE
    if filters.list == "classic":
        size = CLASSICS_SIZE
    pages = max(1, -(-total // size))
    page = min(max(filters.page, 1), pages)
    by_words = filters.sort == "match" and bool(values.get("fts"))
    order = _order(filters, by_words)
    tiers = {}
    if filters.list == "picks":
        order = f"{_TIER}, {order}"
        counts = db.all(
            f"SELECT {_TIER} AS tier, count(*) AS n FROM {_EVALUATED} WHERE {clause} GROUP BY 1",
            values,
        )
        tiers = {row["tier"]: row["n"] for row in counts}
    rows = db.all(
        "SELECT p.id, json_extract(e.result, '$.novelty') AS novelty, "
        f"json_extract(e.result, '$.extension') AS extension, {_SCORE} AS score, {_RELEVANCE} AS relevance, {_TIER} AS tier, e.result "
        f"FROM {_EVALUATED} WHERE {clause} ORDER BY {order} "
        "LIMIT :limit OFFSET :offset",
        {**values, "limit": size, "offset": (page - 1) * size},
    )
    dated = bool(filters.since or filters.until)
    earliest = None
    if filters.since:
        # 同一區目前收錄的最早日期。選得更早時，不能讓人以為那段時間沒有論文。
        area, _ = _where(Filters(list=filters.list))
        earliest = db.one(f"SELECT min(p.published_at) AS day FROM papers p WHERE {area}", values)[
            "day"
        ]
    return {
        "total": total,
        "page": page,
        "pages": pages,
        "size": size,
        "by_words": by_words,
        "tiers": tiers,
        # 只知道年份、因為無法確定而沒有列出的篇數。
        "unsure": count({"loose": "1"}) - total if dated and not filters.loose else 0,
        "earliest": earliest if earliest and filters.since < earliest else None,
        "items": [_item(db, settings, row, row["id"] in withdrawn) for row in rows],
    }


def found_by_check(db: Database, paper_id: int) -> bool:
    """主題關鍵字沒收到，由每週漏抓檢查補上的論文。"""
    return db.one("SELECT 1 FROM coverage_papers WHERE paper_id = ?", (paper_id,)) is not None


def classic(db: Database, paper_id: int) -> dict[str, Any] | None:
    """經典論文的主題與說明，不是經典時回傳 None。"""
    row = db.one(
        "SELECT raw FROM paper_sources WHERE source = ? AND paper_id = ?", (CLASSIC, paper_id)
    )
    return json.loads(row["raw"]) if row else None


def audited(db: Database, paper_id: int) -> list[dict[str, Any]]:
    """來源與論文本身的審核結果，以及顯示用的文字與樣式。"""
    out = []
    for table, labels, waiting in (
        ("venue_audits", audit.LABELS, "來源尚未審核"),
        ("paper_audits", audit.PAPER_LABELS, "內容尚未審核"),
    ):
        row = db.one(f"SELECT * FROM {table} WHERE paper_id = ?", (paper_id,))
        label, style = labels[row["verdict"]] if row else (waiting, "")
        reason = row["reason_zh"] if row else None
        if reason and table == "venue_audits" and row["name"]:
            reason = f"{row['name']}：{reason}"
        if reason and table == "paper_audits" and row["quote"]:
            reason = f"{reason}原文：「{row['quote']}」"
        out.append({"label": label, "style": style, "reason": reason})
    return out


def old_papers(db: Database, paper_ids: list[int]) -> set[int]:
    rows = db.all(
        "SELECT p.id FROM papers p WHERE p.backlog = 1 AND p.id IN (SELECT value FROM json_each(?))",
        (json.dumps(paper_ids),),
    )
    return {row["id"] for row in rows}


def progress(db: Database, backlog: dict[str, Any] | None) -> dict[str, Any]:
    """舊論文評估到哪裡。預計完成日期由每日流程估算，沒有紀錄時是 None。"""
    rows = db.all(
        "SELECT p.id, EXISTS (SELECT 1 FROM evaluations e "
        "WHERE e.paper_id = p.id AND e.stage = 'abstract') AS done, "
        "coalesce(p.abstract, '') = '' OR EXISTS (SELECT 1 FROM evaluation_failures x "
        "WHERE x.paper_id = p.id AND x.tries >= ?) AS empty "
        f"FROM papers p WHERE p.backlog = 1 AND {NOT_CLASSIC}",
        (_MAX_TRIES,),
    )
    excluded = excluded_papers(db)
    ready = [row for row in rows if row["done"] or not (row["empty"] or row["id"] in excluded)]
    done = sum(row["done"] for row in ready)
    finish = (backlog or {}).get("finish_on")
    return {
        "total": len(ready),
        "done": done,
        "left": len(ready) - done,
        "skipped": len(rows) - len(ready),
        "finish": date.fromisoformat(finish) if finish else None,
    }


def notes(db: Database, result: dict[str, Any]) -> dict[str, Any]:
    """讀過全文的筆記，供網頁顯示。"""
    closest = [
        {"paper": paper, "difference": item["difference_zh"]}
        for item in result.get("closest", [])
        if (paper := get_paper(db, item["paper_id"]))
    ]
    return {
        "closest": closest,
        "limitation": result.get("limitation_zh"),
        "next_step": result.get("next_step_zh"),
    }


def _full_reading(db: Database, paper_id: int) -> dict[str, Any] | None:
    """讀過全文的分析，並註明由哪個 AI 讀。"""
    row = db.one(
        "SELECT result, provider FROM evaluations WHERE paper_id = ? AND stage = 'deep' "
        "ORDER BY id DESC LIMIT 1",
        (paper_id,),
    )
    if row is None:
        return None
    result = json.loads(row["result"])
    return notes(db, result) | {
        "ai": AIS.get(row["provider"], row["provider"]),
        "analysis": result["reason_zh"].split("\n"),
        "evidence": result.get("evidence", []),
    }


def _item(db: Database, settings: Settings, row: Any, withdrawn: bool) -> dict[str, Any]:
    paper_id = row["id"]
    paper = get_paper(db, paper_id)
    own, expert = feedback.state(db, paper_id), feedback.state(db, paper_id, "expert")
    picks = db.all(
        "SELECT r.run_id, r.created_at FROM recommendations r JOIN runs ON runs.id = r.run_id "
        "WHERE r.paper_id = ? AND runs.status = 'done' ORDER BY r.id DESC",
        (paper_id,),
    )
    result = json.loads(row["result"]) if row["result"] else None
    known = classic(db, paper_id)
    return {
        "classic": known,
        "paper": paper,
        # 三行：白話說明、論文做了什麼、系統推測。較早的評估只有一行。
        "analysis": result["reason_zh"].split("\n") if result else None,
        "reading": _full_reading(db, paper_id),
        "score": row["score"],
        "novelty": row["novelty"],
        "extension": row["extension"],
        "relevance": row["relevance"],
        "tier": row["tier"] if result else None,
        "topic": known["topic"]
        if known
        else TOPICS.get(result.get("topic"), TOPICS["other"])
        if result
        else None,
        "withdrawn": withdrawn,
        "audit": [] if known else audited(db, paper.id),
        "added": found_by_check(db, paper.id),
        "state": own,
        "expert": expert,
        "picks": picks,
        "standing": None
        if picks or known
        else _standing(db, settings, paper, result, own, expert, withdrawn),
    }


def _standing(
    db: Database,
    settings: Settings,
    paper: Any,
    result: dict[str, Any] | None,
    own: dict[str, Any],
    expert: dict[str, Any],
    withdrawn: bool,
) -> tuple[str, str]:
    """沒有推薦過的論文目前的狀況與原因。還沒輪到評估的是排隊中，不能說成沒有推薦。"""
    row = db.one(
        "SELECT p.backlog, coalesce(x.tries, 0) AS tries FROM papers p "
        "LEFT JOIN evaluation_failures x ON x.paper_id = p.id WHERE p.id = ?",
        (paper.id,),
    )
    # 舊論文不進每日推薦，只看有沒有列入精選。
    no = "沒有列入精選" if row["backlog"] else "沒有推薦"
    judged = own["worth_reading"] if own["worth_reading"] is not None else expert["worth_reading"]
    if withdrawn:
        return no, "作者或 arXiv 已撤回這篇論文"
    if paper.id in predatory_papers(db):
        return no, "審核員判定它來自掠奪性來源、疑似造假或已撤稿"
    if not paper.abstract:
        return "無法評估", "沒有摘要"
    if own["reading_state"] == "read":
        return no, "你已標成已讀"
    if judged == 0:
        who = "AI 專家" if own["worth_reading"] is None else "你"
        return no, f"{who}判斷不值得讀"
    if result is None:
        if row["tries"] >= _MAX_TRIES:
            return "無法評估", "連續三天評估失敗，系統不再嘗試"
        return "排隊等待評估", "還沒輪到，不是被淘汰"
    if row["backlog"]:
        return _curated(settings, result, judged)
    if own["worth_reading"] is not None or own["reading_state"]:
        return no, "你已加入清單或給過意見，系統不會再推薦"
    return _daily_result(db, paper.id)


def _curated(settings: Settings, result: dict[str, Any], judged: int | None) -> tuple[str, str]:
    """評估過的舊論文有沒有列入精選。條件和 _CURATED 相同。"""
    score, least = result["novelty"] + result["extension"], settings.backlog.min_quality
    if result["relevance"] < settings.funnel.min_relevance:
        return "沒有列入精選", f"主題相關度 {result['relevance']:g}，低於門檻"
    if not result["grounded"]:
        return "沒有列入精選", "依據不足：引句無法在原文中找到"
    if score < least:
        return "沒有列入精選", f"新穎加延伸空間 {score:g} 分，未達精選門檻 {least:g}"
    if judged is None:
        return "等待 AI 專家確認", "分數已達精選門檻"
    return "已列入精選", ""


def _daily_result(db: Database, paper_id: int) -> tuple[str, str]:
    """評估過的新論文，最近一次每日流程停在哪一步。"""
    # 版本比較用的紀錄不列入，避免透露是哪一版選的。
    rows = {
        row["stage"]: row
        for row in db.all(
            "SELECT c.stage, c.kept, c.reason, runs.started_at FROM run_candidates c "
            "JOIN runs ON runs.id = c.run_id WHERE c.paper_id = :id AND c.run_id = "
            "(SELECT max(run_id) FROM run_candidates WHERE paper_id = :id)",
            {"id": paper_id},
        )
    }
    stage = next((name for name in reversed(STAGES) if name in rows), None)
    if stage is None or _evaluated_after(db, paper_id, rows[stage]):
        return "等待下次挑選", "已評估，還沒參加每日挑選"
    # 原因裡的「今天」是指評估當天，所以要附上日期。
    day = day_of(datetime.fromisoformat(rows[stage]["started_at"]))
    if rows[stage]["reason"] == pipeline.SLOTS_FULL:
        return "沒有推薦", f"{day.month} 月 {day.day} 日{pipeline.SLOTS_FULL}"
    where = f"{day.month} 月 {day.day} 日{STAGES[stage]}"
    if rows[stage]["kept"]:
        return "沒有推薦", f"{where}通過，但那次流程沒有完成"
    return "沒有推薦", f"{where}：{plain(rows[stage]['reason'])}"


def _evaluated_after(db: Database, paper_id: int, last: Any) -> bool:
    """最近一次只排到初篩、之後才評估的，當時的原因已經過時。"""
    return (
        last["stage"] == "prefilter"
        and not db.one(
            "SELECT EXISTS (SELECT 1 FROM evaluations WHERE paper_id = ? AND stage = 'abstract' "
            "AND created_at <= ?)",
            (paper_id, last["started_at"]),
        )[0]
    )


def reading_counts(db: Database) -> dict[str, int]:
    """稍後讀與已讀各有幾篇。"""
    counts = {
        row["reading_state"]: row["n"]
        for row in db.all(f"SELECT reading_state, count(*) AS n FROM ({_READING}) GROUP BY 1")
    }
    return {"later": counts.get("later", 0), "read": counts.get("read", 0)}


def options(db: Database) -> dict[str, Any]:
    """篩選選單的選項。"""
    return {
        "venues": [
            row["venue"]
            for row in db.all(
                "SELECT venue FROM papers WHERE venue IS NOT NULL GROUP BY venue "
                "ORDER BY count(*) DESC, venue"
            )
        ],
        "statuses": [(status.value, status.label) for status in PubStatus],
        "total": db.one("SELECT count(*) FROM papers")[0],
    }
