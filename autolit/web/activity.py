"""執行紀錄：整理系統處理論文的過程。只讀取，不影響流程。

細節來自 core/activity.py 寫的檔案；開始記錄以前的執行只有資料庫裡的摘要。
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from autolit.core import (
    Database,
    Settings,
    classic_papers,
    get_paper,
    get_papers,
    withdrawn_papers,
)
from autolit.core.activity import EVENTS, KEEP_DAYS
from autolit.core.day import day_of, day_start
from autolit.iterate import audit, expert
from autolit.ranking import abstract_eval, deep_eval, embedding
from autolit.web import feedback, library
from autolit.web.status import CODES, STEPS

AIS = {"codex": "ChatGPT", "antigravity": "Gemini", "ollama": "本地模型"}
LOCAL = "本地模型"
PURPOSES = {
    "abstract": "評估摘要",
    "deep": "閱讀全文",
    "review": "第二個 AI 再評分",
    "expert": "AI 專家判斷值不值得讀",
    "audit": "審核期刊與論文是否可靠",
    "spot_check": "抽查初篩",
    "follow_up": "比對研究方向",
    "propose": "提出研究方向",
    "propose_check": "替研究方向找反證",
    "propose_verify": "讀全文查核研究方向",
    "update_check": "測試新版的命令列工具",
}
# 呼叫清單會接著寫篇數，用短一點的名稱。
SHORT = {"expert": "AI 專家判斷"}
# 一天的批次超過這個數量時，按小時分組。
MAX_BATCH_ROWS = 12
RUNS = {"daily": "每日流程", "weekly": "每週流程"}
SOURCES = {
    "arxiv": "arXiv", "openalex": "OpenAlex", "acl": "ACL Anthology", "paperlists": "會議論文名單",
    "jmlr": "JMLR", "eccv": "ECCV", "ecir": "ECIR", "manual": "手動匯入",
    "classic": "經典論文清單",
}  # fmt: skip
# 模型回覆的欄位名稱。
FIELDS = {
    "relevance": "主題相關",
    "novelty": "新穎",
    "extension": "延伸空間",
    "novelty_type": "新穎類型",
    "topic": "主題",
    "plain_zh": "白話說明",
    "did_zh": "論文做了什麼",
    "idea_zh": "可以怎麼延伸（推測）",
    "novelty_quote": "支持新穎的原文",
    "extension_quote": "支持延伸的原文",
    "on_topic": "切題",
    "reason_zh": "理由",
    "limitation_zh": "限制",
    "next_step_zh": "下一步實驗",
    "closest": "最接近的既有論文",
    "difference_zh": "差異",
    "limitation": "指出限制",
    "next_step": "能寫出下一步實驗",
    "unsolved": "問題尚未解決",
    "resources": "資源可取得",
    "feasible": "小型實驗室可行",
    "id": "論文編號",
}
VALUES = {
    "new_mechanism": "新機制",
    "new_combination": "新組合",
    "new_setting": "新場景",
    "tuning": "參數調整",
} | library.TOPICS
MAX_RUNS = 40
_CALL_ID = re.compile(r"[0-9a-f]{32}")


def folder(settings: Settings) -> Path:
    return settings.data_dir / "activity"


def running(settings: Settings) -> bool:
    """流程執行時會鎖住檔案。這裡只試著讀，不會搶走鎖而讓流程以為有別人在執行。"""
    if os.name != "nt":
        return False  # 其他系統上鎖住的檔案照樣能讀，無法這樣判斷
    try:
        with open(settings.data_dir / "weekly.lock", "rb", buffering=0) as handle:
            handle.read(1)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


@lru_cache(maxsize=KEEP_DAYS + 5)
def _read_day(path: Path, size: int, changed: int) -> tuple[dict[str, Any], ...]:
    events = []
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            event["at"] = datetime.fromisoformat(event["at"])
        except (ValueError, KeyError, TypeError):
            continue  # 寫到一半的行
        events.append(event)
    return tuple(events)


def events(settings: Settings, days: int | None = None) -> list[dict[str, Any]]:
    """留下的事件，由舊到新。days 是只讀最近有紀錄的幾天。"""
    found = sorted(folder(settings).glob(f"????-??-??/{EVENTS}"))
    out: list[dict[str, Any]] = []
    for path in found[-days:] if days else found:
        try:
            stat = path.stat()
            out += _read_day(path, stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            continue  # 剛好被清掉
    return sorted(out, key=lambda event: event["at"])


def calls(found: Iterable[dict[str, Any]], active: bool = False) -> dict[str, dict[str, Any]]:
    """把每次呼叫的開始與結束合成一筆。active 為假時，沒有結束的都是中斷。"""
    out: dict[str, dict[str, Any]] = {}
    for event in found:
        if event["event"] != "call":
            continue
        call = out.setdefault(event["id"], {"id": event["id"], "started": event["at"]})
        call |= {
            "ai": AIS.get(event["provider"], event["provider"]),
            "model": event["model"],
            "purpose": event["purpose"],
            "label": PURPOSES.get(event["purpose"], event["purpose"]),
            "short": SHORT.get(event["purpose"])
            or PURPOSES.get(event["purpose"], event["purpose"]),
            "papers": event["papers"],
        }
        if event["state"] == "end":
            call |= {
                "state": "ok" if event["ok"] else "failed",
                "seconds": event["seconds"],
                "error": event["error"],
            }
        else:
            call.setdefault("state", "running" if active else "interrupted")
    return out


def steps(found: list[dict[str, Any]], active: bool) -> list[dict[str, Any]]:
    """每個步驟的開始、結束，以及期間的模型呼叫。只有最後一步可能還在執行。"""
    out: list[dict[str, Any]] = []
    for event in found:
        if event["event"] == "step":
            if event["state"] == "start":
                out.append(
                    {
                        "run_id": event["run_id"],
                        "name": event["name"],
                        "label": step_label(event["name"]),
                        "started": event["at"],
                        "ended": None,
                        "code": None,
                        "state": "interrupted",
                        "events": [],
                    }
                )
            elif out and out[-1]["name"] == event["name"] and not out[-1]["ended"]:
                out[-1] |= {
                    "ended": event["at"],
                    "code": event.get("code"),
                    "state": "failed" if event.get("code") else "ok",
                }
        elif out and not out[-1]["ended"]:
            out[-1]["events"].append(event)
    if active and out and not out[-1]["ended"]:
        out[-1]["state"] = "running"
    for step in out:
        step["calls"] = list(calls(step["events"], step["state"] == "running").values())
        step["local"] = sum(e["event"] == "embed" for e in step["events"]) > 0
        step["seconds"] = (
            (step["ended"] - step["started"]).total_seconds() if step["ended"] else None
        )
    return out


def step_label(name: str) -> str:
    return STEPS.get(name, (name,))[0]


def _progress(step: dict[str, Any]) -> dict[str, Any] | None:
    """目前這一批模型工作做到第幾篇。"""
    plans = [e for e in step["events"] if e["event"] == "plan"]
    if not plans:
        return None
    plan = plans[-1]
    done = {
        pid
        for call in step["calls"]
        if call["state"] == "ok"
        and call["purpose"] == plan["purpose"]
        and call["started"] >= plan["at"]
        for pid in call["papers"]
    }
    return {
        "label": PURPOSES.get(plan["purpose"], plan["purpose"]),
        "done": len(done & set(plan["papers"])),
        "total": len(plan["papers"]),
    }


def now(db: Database, settings: Settings) -> dict[str, Any]:
    """現在在做什麼。沒有在執行時，說明上次停在哪裡。"""
    active = running(settings)
    # 跨過午夜的執行會分在兩天的檔案裡。
    found = steps(events(settings, days=2), active)
    last = found[-1] if found else None
    out: dict[str, Any] = {"active": active, "step": last, "working": [], "local": None}
    if not active or not last or last["state"] != "running":
        out["step"] = last if last and last["state"] == "interrupted" and not active else None
        return out
    working = [call for call in last["calls"] if call["state"] == "running"]
    papers = {p.id: p for p in get_papers(db, {pid for c in working for pid in c["papers"]})}
    out["working"] = [
        call | {"items": [papers[pid] for pid in call["papers"] if pid in papers]}
        for call in working
    ]
    progress = _progress(last)
    out["progress"] = progress if progress and progress["done"] < progress["total"] else None
    # 論文換成數字時不會同時呼叫其他模型，最後一筆事件就是目前的進度。
    latest = last["events"][-1] if last["events"] else None
    if latest and latest["event"] == "embed" and latest["done"] < latest["total"]:
        out["local"] = latest
    return out


def _moment(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def _recommendation(db: Database, run: Any, names: dict[str, Any]) -> Any:
    """這次流程產生的推薦紀錄。推薦還沒完成時，找同一時段開始的那一次。"""
    result = (names.get("recommend") or {}).get("result")
    if result:
        return db.one("SELECT * FROM runs WHERE id = ?", (result,))
    return db.one(
        "SELECT * FROM runs WHERE kind = 'recommend' AND id > ? AND id < coalesce("
        "(SELECT min(id) FROM runs WHERE kind IN ('daily', 'weekly') AND id > ?), 1e18) "
        "ORDER BY id DESC LIMIT 1",
        (run["id"], run["id"]),
    )


def _outcome(db: Database, run: Any, name: str, entry: dict[str, Any], picked: Any) -> str:
    """一句話說明這一步的結果。沒看過的步驟不猜。"""
    result = entry.get("result")
    if name == "backlog":
        # 資料庫的步驟結果只留下最後一批，合計要另外算。
        return _backlog_text(db, run)
    if name == "recommend" and picked:
        stats = json.loads(picked["stats"])
        parts = [
            (stats.get("prefilter"), "{:,} 篇進入候選"),
            (stats.get("deep_read"), "讀了 {} 篇全文"),
            (stats.get("recommended"), "推薦 {} 篇"),
        ]
        return "，".join(text.format(n) for n, text in parts if n is not None)
    if name == "versions" and isinstance(result, str):
        return re.sub(
            r"回測沒有找到更好的設定（目前 AUC ([\d.]+)）",
            r"沒有找到更準的排序方式，維持原本的設定。排序準度 \1（1 是全對，0.5 等於隨機）",
            result,
        ).replace("回測 AUC", "排序準度")
    if name == "proposals" and isinstance(result, list):
        return f"提出 {len(result)} 個研究方向"
    if name == "backup" and result:
        return "資料庫已備份"
    if not isinstance(result, dict):
        return ""
    if name == "fetch":
        reports = [result.get("cloud") or {}, result.get("direct") or {}]
        return f"新收錄 {sum(r.get('inserted', 0) for r in reports):,} 篇論文"
    if name == "expert" and "judged" in result:
        return f"判斷 {result['judged']} 篇，{result.get('worth_reading', 0)} 篇值得讀"
    if name == "audit" and "judged" in result:
        flagged = result["flagged"] + result.get("papers_flagged", 0)
        text = f"審核 {result['judged']} 種新來源、{result.get('papers', 0)} 篇新論文"
        return f"{text}，{flagged} 筆有疑慮" if flagged else text
    if name == "tools":
        return _tools_text(result)
    if name == "coverage" and "until" not in result:
        return result.get("note", "")
    if name == "coverage":
        note = f"。{result['note']}" if result.get("note") else ""
        return f"看過 {result['checked']:,} 篇 arXiv 新論文，補進 {result['added']} 篇{note}"
    if name == "spot_check" and "checked" in result:
        found = f"{result['missed']} 篇其實達到門檻，會重新考慮" if result["missed"] else "沒有漏掉"
        return f"請 ChatGPT 重評 {result['checked']} 篇被篩掉的論文，{found}"
    if name == "follow_up" and "compared" in result:
        return f"比對 {result['compared']} 組論文與研究方向"
    return ""


def _tools_text(result: dict[str, Any]) -> str:
    if result.get("updated"):
        return f"已從 {result['from']} 更新到 {result['version']}"
    if result.get("rejected"):
        return f"新版 {result['rejected']} 沒有通過測試，繼續使用 {result['version']}"
    return f"目前是 {result['version']}，沒有更換"


def _counted(db: Database, start: str, end: str) -> list[dict[str, Any]]:
    """開始留下詳細紀錄以前，資料庫只有每次呼叫的時間與用途。"""
    rows = db.all(
        "SELECT provider, model, purpose, count(*) AS n, sum(ok = 0) AS failed, "
        "sum(seconds) AS seconds FROM llm_calls WHERE created_at >= ? AND created_at <= ? "
        "GROUP BY 1, 2, 3 ORDER BY min(id)",
        (start, end),
    )
    return [
        dict(row)
        | {
            "ai": AIS.get(row["provider"], row["provider"]),
            "label": PURPOSES.get(row["purpose"], row["purpose"]),
        }
        for row in rows
    ]


def run_list(db: Database, settings: Settings) -> list[dict[str, Any]]:
    """最近的執行，由新到舊。"""
    active = running(settings)
    rows = db.all(
        "SELECT * FROM runs WHERE kind IN ('daily', 'weekly') ORDER BY id DESC LIMIT ?", (MAX_RUNS,)
    )
    out = []
    for index, row in enumerate(rows):
        names = json.loads(row["stats"]).get("steps") or {}
        picked = _recommendation(db, row, names)
        failed = [step_label(name) for name, entry in names.items() if "error" in entry]
        words = [
            _outcome(db, row, name, names[name], picked)
            for name in ("fetch", "recommend", "backlog")
            if name in names
        ]
        out.append(
            {
                "id": row["id"],
                "title": RUNS[row["kind"]],
                "started": row["started_at"],
                "finished": row["finished_at"],
                "state": _run_state(row, active and index == 0),
                "failed": failed,
                "summary": "；".join(filter(None, words)),
                "day": day_of(_moment(row["started_at"])),
            }
        )
    return out


def _run_state(row: Any, active: bool) -> str:
    if row["status"] == "running":
        return "running" if active else "interrupted"
    return "ok" if row["status"] == "done" else "failed"


def run_detail(db: Database, settings: Settings, run_id: int) -> dict[str, Any] | None:
    row = db.one("SELECT * FROM runs WHERE id = ? AND kind IN ('daily', 'weekly')", (run_id,))
    if row is None:
        return None
    active = running(settings)
    stats = json.loads(row["stats"])
    names = stats.get("steps") or {}
    picked = _recommendation(db, row, names)
    recorded = [s for s in steps(events(settings), active) if s["run_id"] == run_id]
    last = {step["name"]: index for index, step in enumerate(recorded)}
    for index, step in enumerate(recorded):
        entry = names.get(step["name"]) or {}
        # 同一步做過不只一次時，資料庫只留下最後一次的結果。
        latest = last[step["name"]] == index
        step["text"] = _outcome(db, row, step["name"], entry, picked) if latest else _tally(step)
        step["why"], step["todo"] = _why(step["code"]) if step["code"] else ("", "")
        step["raw"] = entry.get("error") if latest and step["code"] else None
    recorded, batches = _merge_batches(db, row, recorded)
    known = {step["name"] for step in [*recorded, *batches]}
    order = list(names)
    for name, entry in names.items():
        if name in known:
            continue
        code = entry.get("code", "internal") if "error" in entry else None
        why, todo = _why(code) if code else ("", "")
        step = {
            "name": name, "label": step_label(name), "started": None, "ended": None,
            "seconds": None, "state": "failed" if code else "ok", "calls": [], "local": False,
            "text": _outcome(db, row, name, entry, picked), "why": why, "todo": todo,
            "raw": entry.get("error"),
        }  # fmt: skip
        # 紀錄從中途才開始時，仍照流程的順序排。
        after = (
            index
            for index, other in enumerate(recorded)
            if other["name"] in order and order.index(other["name"]) > order.index(name)
        )
        recorded.insert(next(after, len(recorded)), step)
    recorded += batches
    for step in recorded:
        step["ais"] = sorted({(c["ai"], c["model"]) for c in step["calls"]})
    end = row["finished_at"] or "9999"
    return {
        "id": run_id,
        "title": RUNS[row["kind"]],
        "started": row["started_at"],
        "finished": row["finished_at"],
        "state": _run_state(row, active),
        "steps": recorded,
        "detailed": bool(known),
        "counted": _counted(db, row["started_at"], end) if not known else [],
        "papers": _papers(db, picked) if picked else None,
    }


def _merge_batches(
    db: Database, run: Any, found: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """舊論文一天會分很多批看，合成一筆放在最後才看得清楚。回傳其他步驟與這一筆。"""
    every = [s for s in found if s["name"] == "backlog"]
    if not every:
        return found, []
    results = _backlog_results(db, run)
    noted = _share_results(every, results)
    # 額度還沒恢復時，每次檢查都沒有事做，不必列出。
    batches = [s for s in every if s["calls"] or s["results"] or s["state"] != "ok"] or every[-1:]
    last = batches[-1]
    minutes = Counter(_minute(s["started"]) for s in batches)
    for index, step in enumerate(batches):
        later = batches[index + 1 :]
        step |= {
            "number": index + 1 if minutes[_minute(step["started"])] > 1 else None,
            "text": _backlog_words(step["results"]),
            "resumed": step["state"] in ("failed", "interrupted")
            and any(s["results"] for s in later),
        }
    merged = last | {
        "started": batches[0]["started"],
        "seconds": last["seconds"] if len(batches) == 1 else None,
        "until": last["ended"] if len(batches) > 1 else None,
        "text": _backlog_text(db, run),
        "calls": [call for s in batches for call in s["calls"]],
        "local": any(s["local"] for s in batches),
        "batches": batches,
        "hours": _by_hour(batches) if len(batches) > MAX_BATCH_ROWS else None,
        "unnoted": len({pid for name, pid, _ in results if name == "abstract"} - noted),
        # 每日流程結束後，電腦空檔時接著做的也記在同一次執行。
        "later": bool(run["finished_at"] and last["started"] >= _moment(run["finished_at"])),
    }
    if every[-1] is not last and last["state"] == "failed":
        # 失敗的那一批之後已經接著做，就不算失敗。
        merged |= {"state": "ok", "why": "", "todo": "", "raw": None}
    return [s for s in found if s["name"] != "backlog"], [merged]


def _minute(moment: datetime) -> str:
    return f"{moment.astimezone():%Y-%m-%d %H:%M}"


def _share_results(batches: list[dict[str, Any]], results: list[tuple[str, int, datetime]]) -> set:
    """把資料庫裡的結果分給產生它的那一批，回傳分到的摘要論文。"""
    for step in batches:
        step["results"] = set()
        step["asked"] = {(c["purpose"], pid) for c in step["calls"] for pid in c["papers"]}
    noted = set()
    for name, pid, at in results:
        # 資料庫的時間只到秒，紀錄到毫秒。
        during = [
            s
            for s in batches
            if s["started"].replace(microsecond=0) <= at and (not s["ended"] or at <= s["ended"])
        ]
        # 有呼叫紀錄的批次只算交給它的論文，沒有的才用時間判斷。
        owners = [s for s in during if (name, pid) in s["asked"]]
        owners = owners or [s for s in during if not s["calls"]]
        if owners:
            owners[-1]["results"].add((name, pid))
            if name == "abstract":
                noted.add(pid)
    return noted


def _by_hour(batches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """批次很多時按小時分組，沒有批次的小時不列。"""
    out = []
    for start, group in groupby(
        batches, key=lambda s: s["started"].astimezone().replace(minute=0, second=0, microsecond=0)
    ):
        items = list(group)
        bad = []
        for state, label in (("failed", "失敗"), ("interrupted", "中斷")):
            if found := [s for s in items if s["state"] == state]:
                resumed = all(s["resumed"] for s in found)
                bad.append(
                    (state, f"{len(found)} 批{label}" + ("，後來已接著做" if resumed else ""))
                )
        out.append(
            {
                "started": start,
                "ended": start + timedelta(hours=1),
                "text": _backlog_words({pair for s in items for pair in s["results"]}),
                "batches": items,
                "bad": bad,
                "running": any(s["state"] == "running" for s in items),
            }
        )
    return out


def _backlog_results(db: Database, run: Any) -> list[tuple[str, int, datetime]]:
    """這次執行存下的舊論文結果，包含流程結束後分批接著看的：用途、論文、時間。

    從資料庫計算，紀錄檔不完整或已刪除也不影響。條件和 backlog.evaluated_on 相同，
    但不限定模型，換模型後以前的篇數才不會變成 0。同一天執行過不只一次時，各算各的。
    """
    started = _moment(run["started_at"])
    following = db.one(
        "SELECT min(started_at) FROM runs WHERE kind = ? AND id > ?", (run["kind"], run["id"])
    )[0]
    ends = [day_start(started) + timedelta(days=1)]
    if following:
        ends.append(_moment(following))
    window = [f"{at:%Y-%m-%dT%H:%M:%SZ}" for at in (started, min(ends))]
    rows = db.all(
        "SELECT 'abstract' AS name, e.paper_id, e.created_at FROM evaluations e "
        "JOIN papers p ON p.id = e.paper_id "
        "WHERE e.stage = 'abstract' AND p.backlog = 1 AND e.created_at >= ? AND e.created_at < ? "
        "UNION ALL SELECT 'expert', f.paper_id, f.created_at FROM feedback f "
        "JOIN feedback_models m ON m.feedback_id = f.id "
        "WHERE m.purpose = 'backlog' AND f.created_at >= ? AND f.created_at < ?",
        (*window, *window),
    )
    return [(row["name"], row["paper_id"], _moment(row["created_at"])) for row in rows]


def _backlog_done(db: Database, run: Any) -> tuple[int, int]:
    """這次執行看完幾篇舊論文、AI 專家判斷幾篇。"""
    found = {(name, pid) for name, pid, _ in _backlog_results(db, run)}
    judged = sum(name == "expert" for name, _ in found)
    return len(found) - judged, judged


def _backlog_text(db: Database, run: Any) -> str:
    papers, judged = _backlog_done(db, run)
    text = f"評估 {papers:,} 篇舊論文"
    return f"{text}，AI 專家判斷 {judged:,} 篇" if judged else text


def _backlog_words(results: set[tuple[str, int]]) -> str:
    """一批或一小時的實際結果。"""
    judged = sum(name == "expert" for name, _ in results)
    words = [
        f"{label} {n:,} 篇"
        for label, n in (("評估", len(results) - judged), ("AI 專家判斷", judged))
        if n
    ]
    return "，".join(words) or "沒有完成的論文"


def _tally(step: dict[str, Any]) -> str:
    count: Counter[str] = Counter()
    for call in step["calls"]:
        if call["state"] == "ok":
            count[call["label"]] += len(call["papers"])
    return "，".join(f"{label} {n:,} 篇" for label, n in count.items())


def _why(code: str) -> tuple[str, str]:
    return CODES.get(code, CODES["internal"])


def _papers(db: Database, picked: Any) -> dict[str, Any]:
    """這次推薦看過的論文，以及推薦或淘汰的原因。沒進入評估的只列篇數。"""
    rows = db.all(
        "SELECT paper_id, stage, kept, reason FROM run_candidates WHERE run_id = ?", (picked["id"],)
    )
    latest: dict[int, Any] = {}
    order = list(library.STAGES)
    waiting: Counter[str] = Counter()
    for row in sorted(rows, key=lambda r: order.index(_stage(r["stage"]))):
        if _stage(row["stage"]) != "prefilter":
            latest[row["paper_id"]] = row
    entered = set(latest)
    for pid, row in _prefiltered(rows).items():
        if pid not in entered and not row["kept"]:
            waiting[library.plain(row["reason"])] += 1
    recommended = {
        row["paper_id"]
        for row in db.all("SELECT paper_id FROM recommendations WHERE run_id = ?", (picked["id"],))
    }
    papers = {p.id: p for p in get_papers(db, entered | recommended)}
    left = [
        {"paper": papers[pid], "why": library.plain(row["reason"])}
        for pid, row in latest.items()
        if pid in papers and pid not in recommended
    ]
    return {
        "recommended": [papers[pid] for pid in sorted(recommended) if pid in papers],
        "left": left,
        "waiting": waiting.most_common(),
    }


def _stage(name: str) -> str:
    """比較排序方法時會多記一份，合在一起顯示，不透露是哪一份。"""
    return name.removesuffix("_candidate")


def _prefiltered(rows: Iterable[Any]) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for row in rows:
        if _stage(row["stage"]) == "prefilter" and (
            row["paper_id"] not in out or row["kept"] > out[row["paper_id"]]["kept"]
        ):
            out[row["paper_id"]] = row
    return out


# ---- 一次呼叫 ----


def call_detail(db: Database, settings: Settings, call_id: str) -> dict[str, Any] | None:
    if not _CALL_ID.fullmatch(call_id):
        return None
    call = calls(events(settings), running(settings)).get(call_id)
    if call is None:
        return None
    content = _content(settings, call_id)
    prompt, reply = content.get("prompt"), content.get("reply")
    rules, data = _split(prompt) if prompt else (None, None)
    return {
        **call,
        "items": get_papers(db, call["papers"]),
        "rules": rules,
        "data": data,
        "answers": _answers(db, reply) if reply else [],
        "raw": json.dumps(reply, ensure_ascii=False, indent=2) if reply else None,
        "why": _why("quota" if "額度" in (call.get("error") or "") else "model")[0]
        if call["state"] == "failed"
        else None,
    }


def _content(settings: Settings, call_id: str) -> dict[str, Any]:
    for path in folder(settings).glob(f"????-??-??/calls/{call_id}.json.gz"):
        try:
            return json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, ValueError, EOFError):
            break
    return {}


def _split(prompt: str) -> tuple[str, str | None]:
    """分成指令與論文資料。論文資料是獨立一行開始的 JSON。"""
    found = re.search(r"\n(?=[\[{]\s*[\"{\n])", prompt)
    if not found:
        return prompt.strip(), None
    return prompt[: found.start()].strip(), prompt[found.end() :].strip()


def _answers(db: Database, reply: dict[str, Any]) -> list[dict[str, Any]]:
    """把回覆整理成每篇一段。格式不同的回傳整份一段。"""
    items = reply.get("papers")
    if not isinstance(items, list):
        return [{"paper": None, "scores": _scores(reply), "lines": _lines(reply)}]
    papers = {
        p.id: p for p in get_papers(db, [i["id"] for i in items if isinstance(i.get("id"), int)])
    }
    return [
        {"paper": papers.get(item.get("id")), "scores": _scores(item), "lines": _lines(item)}
        for item in items
    ]


_SCORES = ("relevance", "novelty", "extension")


def _scores(item: dict[str, Any]) -> list[tuple[str, str]]:
    """分數與滿分。AI 專家的新穎與延伸最高 2 分，其他評分最高 10 分。"""
    most = 2 if "on_topic" in item else 10
    found = [
        (FIELDS[key], f"{item[key]:g} / {most}")
        for key in _SCORES
        if isinstance(item.get(key), int | float)
    ]
    return [("切題", _text(item["on_topic"])), *found] if "on_topic" in item else found


def _lines(item: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (FIELDS.get(key, key), _text(value))
        for key, value in item.items()
        if key not in ("id", "on_topic", *_SCORES)
    ]


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, dict):
        return "、".join(f"{FIELDS.get(k, k)} {_text(v)}" for k, v in value.items())
    if isinstance(value, list):
        return "；".join(_text(v) for v in value) or "無"
    return VALUES.get(value, value) if isinstance(value, str) else str(value)


# ---- 每個 AI 收到的指令 ----


def instructions(settings: Settings) -> list[dict[str, Any]]:
    """目前使用的指令，直接取自程式。"""
    topic = abstract_eval.topic_text(settings)
    models = settings.llm.models
    primary, judge = settings.llm.primary, settings.llm.expert
    screen = settings.llm.screeners[-1]
    here = "（這裡放論文資料）"
    out = [
        {
            "ai": AIS.get(screen, screen),
            "model": models.get(screen),
            "label": "評估摘要",
            "does": "一次看 10 篇的標題和摘要，替每篇打分數並寫中文說明。",
            "text": abstract_eval._PROMPT.format(topic=topic, papers=here),
        },
        {
            "ai": AIS.get(primary, primary),
            "model": models.get(primary),
            "label": "閱讀全文",
            "does": "分數較高的論文，一次讀一篇全文，並和相近的既有論文比較後重新評分。",
            "text": deep_eval._PROMPT.format(topic=topic, paper=here),
        },
    ]
    if judge:
        out.append(
            {
                "ai": AIS.get(judge, judge),
                "model": models.get(judge),
                "label": "AI 專家判斷",
                "does": "只看標題和摘要，獨立判斷值不值得讀。它看不到評分，也不知道哪些是推薦的。",
                "text": expert._PROMPT.format(
                    topic=settings.topics.description.strip(), papers=here
                ),
            }
        )
    if settings.llm.auditor:
        name, model = settings.llm.auditor.split("/", 1)
        out.append(
            {
                "ai": AIS.get(name, name),
                "model": model,
                "label": "來源審核",
                "does": "只看期刊或會議的名稱、DOI 代碼與網域，判斷是不是掠奪性的。不看論文內容，也不影響評分。",
                "text": audit._PROMPT.format(items=here),
            }
        )
        out.append(
            {
                "ai": AIS.get(name, name),
                "model": model,
                "label": "論文審核",
                "does": "只看標題和摘要，找出疑似論文工廠或造假的論文。不評論文好壞，也不影響評分。",
                "text": audit._PAPERS_PROMPT.format(today="（當天日期）", papers=here),
            }
        )
    return out


def local_input(settings: Settings) -> str:
    """交給本地模型的主題描述原文。"""
    return f"Instruct: {embedding._TASK}\nQuery:{settings.topics.description.strip()}"


# ---- 一篇論文走過的過程 ----


class TopicMatch:
    """每篇論文和主題有多接近。用流程留下的主題向量計算，不必再執行模型。"""

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._found: dict[int, tuple[float, int, str]] = {}

    def of(self, db: Database, settings: Settings, paper_id: int) -> dict[str, Any] | None:
        path = folder(settings) / "topic.json"
        try:
            changed = path.stat().st_mtime_ns
        except OSError:
            return None
        count = db.one("SELECT count(*), max(paper_id) FROM embeddings")
        key = (path, changed, *count)
        if key != self._key:
            try:
                found = self._compute(db, json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError):
                return None
            self._found, self._key = found, key
        if paper_id not in self._found:
            return None
        score, rank, term = self._found[paper_id]
        return {"score": score, "rank": rank, "total": len(self._found), "term": term}

    @staticmethod
    def _compute(db: Database, topic: dict[str, Any]) -> dict[int, tuple[float, int, str]]:
        rows = db.all("SELECT paper_id, vector FROM embeddings WHERE model = ?", (topic["model"],))
        if not rows:
            return {}
        terms = topic["terms"]
        queries = np.frombuffer(base64.b64decode(topic["vectors"]), dtype="<f4")
        queries = queries.reshape(len(terms) + 1, -1)
        matrix = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        scores = matrix @ queries.T
        # 和 ranking.embedding.topic_similarity 相同：整體描述與最接近的子題各占一半。
        blended = (scores[:, 0] + scores[:, 1:].max(axis=1)) / 2
        nearest = scores[:, 1:].argmax(axis=1)
        order = np.argsort(-blended, kind="stable")
        return {
            rows[i]["paper_id"]: (float(blended[i]), rank, terms[nearest[i]])
            for rank, i in enumerate(order, start=1)
        }


def journey(
    db: Database, settings: Settings, paper_id: int, match: TopicMatch
) -> dict[str, Any] | None:
    paper = get_paper(db, paper_id)
    if paper is None:
        return None
    asked = [c for c in calls(events(settings)).values() if paper_id in c["papers"]]
    entries = [_collected(db, paper_id), *_selections(db, paper_id)]
    entries += _evaluations(db, paper_id, asked)
    entries += _verdicts(db, paper_id, asked)
    entries += [
        {
            "at": _moment(row["created_at"]),
            "who": "一般程式",
            "title": "列入推薦",
            "state": "yes",
            "href": f"/runs/{row['run_id']}#paper-{paper_id}",
        }
        for row in db.all(
            "SELECT run_id, created_at FROM recommendations WHERE paper_id = ?", (paper_id,)
        )
    ]
    vector = db.one(
        "SELECT vector FROM embeddings WHERE paper_id = ? AND model = ?",
        (paper_id, settings.embedding.model),
    )
    numbers = np.frombuffer(vector["vector"], dtype=np.float32) if vector else None
    return {
        "paper": paper,
        "standing": _standing(db, settings, paper),
        "match": match.of(db, settings, paper_id),
        "numbers": None
        if numbers is None
        else {"count": len(numbers), "sample": [f"{n:.3f}" for n in numbers[:5]]},
        "sent": f"{paper.title}\n{paper.abstract or ''}".strip(),
        "entries": sorted(entries, key=lambda entry: entry["at"]),
    }


def _standing(db: Database, settings: Settings, paper: Any) -> tuple[str, str]:
    if row := db.one(
        "SELECT max(created_at) AS at FROM recommendations WHERE paper_id = ?", (paper.id,)
    ):
        if row["at"]:
            day = day_of(_moment(row["at"]))
            return "已推薦", f"{day.month} 月 {day.day} 日列入推薦"
    row = db.one(
        "SELECT result FROM evaluations WHERE paper_id = ? AND stage = 'abstract' "
        "ORDER BY provider = ? DESC, id DESC LIMIT 1",
        (paper.id, settings.llm.primary),
    )
    return library._standing(
        db,
        settings,
        paper,
        json.loads(row["result"]) if row else None,
        feedback.state(db, paper.id),
        feedback.state(db, paper.id, "expert"),
        paper.id in withdrawn_papers(db),
    )


def _collected(db: Database, paper_id: int) -> dict[str, Any]:
    row = db.one("SELECT created_at, backlog FROM papers WHERE id = ?", (paper_id,))
    names = dict.fromkeys(
        SOURCES.get(s["source"].split(":")[0], s["source"])
        for s in db.all("SELECT source FROM paper_sources WHERE paper_id = ?", (paper_id,))
    )
    area = "放進舊論文庫" if row["backlog"] else "當作新論文處理"
    if db.one("SELECT 1 FROM coverage_papers WHERE paper_id = ?", (paper_id,)):
        area = f"關鍵字沒有收到，由每週的漏抓檢查補進，{area}"
    if paper_id in classic_papers(db):
        area = "這是經典論文，只供查閱，不評分也不進每日推薦"
    return {
        "at": _moment(row["created_at"]),
        "who": "一般程式",
        "title": "收錄論文",
        "text": f"來源：{'、'.join(names)}。{area}。" if names else f"{area}。",
    }


def _selections(db: Database, paper_id: int) -> list[dict[str, Any]]:
    """每次推薦時的去留。連續幾次都在同一關停下時合成一筆。"""
    rows = db.all(
        "SELECT c.*, runs.started_at, runs.stats, "
        "coalesce(runs.finished_at, runs.started_at) AS ended "
        "FROM run_candidates c JOIN runs ON runs.id = c.run_id "
        "WHERE c.paper_id = ? ORDER BY c.run_id",
        (paper_id,),
    )
    by_run: dict[int, list[Any]] = {}
    for row in rows:
        by_run.setdefault(row["run_id"], []).append(row)
    out: list[dict[str, Any]] = []
    for group in by_run.values():
        first = _prefiltered(group).get(paper_id)
        if first:
            entry = {
                "at": _moment(first["started_at"]),
                "who": f"{LOCAL}與一般程式",
                "title": "初步篩選",
                "text": _passed(db, first) if first["kept"] else _stopped(db, first),
                "stop": None if first["kept"] else re.sub(r"\d+", "", first["reason"] or ""),
                "times": 1,
            }
            if out and entry["stop"] and out[-1].get("stop") == entry["stop"]:
                entry["times"] = out[-1]["times"] + 1
                out[-1] = entry
            else:
                out.append(entry)
        order = list(library.STAGES)
        later = sorted(
            (r for r in group if _stage(r["stage"]) != "prefilter"),
            key=lambda r: order.index(_stage(r["stage"])),
        )
        if later:
            out.append(
                {
                    "at": _moment(later[-1]["ended"]),
                    "who": "一般程式",
                    "title": "依分數挑選",
                    "text": _chosen(db, later),
                }
            )
    return out


def _has_result(db: Database, paper_id: int, stage: str, before: str) -> bool:
    return bool(
        db.one(
            "SELECT EXISTS (SELECT 1 FROM evaluations WHERE paper_id = ? AND stage = ? "
            "AND created_at <= ?)",
            (paper_id, stage, before),
        )[0]
    )


def _by_place(db: Database, run_id: int) -> bool:
    """這次是否依名次決定評估哪些論文。每日的新論文不看名次，由新到舊輪流評估。"""
    return bool(
        db.one(
            "SELECT EXISTS (SELECT 1 FROM run_candidates WHERE run_id = ? "
            "AND reason LIKE '初篩排名未進前%')",
            (run_id,),
        )[0]
    )


_HOW = "名次綜合了主題相近程度和關鍵字等條件。"


def _passed(db: Database, row: Any) -> str:
    if _has_result(db, row["paper_id"], "abstract", row["started_at"]):
        return "通過。以前已經評估過，直接沿用分數，不佔名額。"
    if json.loads(row["stats"]).get("mode") == "daily" and not _by_place(db, row["run_id"]):
        return "通過。這篇是新論文，輪到就會評估，不看名次。"
    place = _place(db, row["run_id"], row["paper_id"])
    return f"通過，排進這次要評估的名單。{place}{_HOW if place else ''}"


def _stopped(db: Database, row: Any) -> str:
    text = f"{library.plain(row['reason'])}。"
    if not (row["reason"] or "").startswith("初篩排名"):
        return text
    place = _place(db, row["run_id"], row["paper_id"])
    return f"{text}{place}{_HOW if place else ''}"


def _chosen(db: Database, rows: list[Any]) -> str:
    """最後挑選的結果。沒讀全文的論文也會進到後面的排名，不能寫成讀過全文。"""
    last = rows[-1]
    stages = {_stage(row["stage"]) for row in rows}
    read = _has_result(db, last["paper_id"], "deep", last["ended"])
    text = ""
    if "deep" in stages or "select" in stages:
        text = "依全文的分數排名。" if read else "這篇沒有讀全文，依摘要的分數排名。"
    if not last["kept"]:
        return f"{text}{library.plain(last['reason'])}。"
    return f"{text}入選。" if _stage(last["stage"]) == "select" else f"{text}通過這一關。"


def _place(db: Database, run_id: int, paper_id: int) -> str:
    """初篩排第幾。同時比較兩種排序方法時不顯示，避免透露是哪一種選的。"""
    if db.one(
        "SELECT 1 FROM run_candidates WHERE run_id = ? AND stage = 'prefilter_candidate' LIMIT 1",
        (run_id,),
    ):
        return ""
    row = db.one(
        "SELECT count(*) AS total, 1 + sum(score > (SELECT score FROM run_candidates "
        "WHERE run_id = :run AND paper_id = :id AND stage = 'prefilter')) AS place "
        "FROM run_candidates WHERE run_id = :run AND stage = 'prefilter'",
        {"run": run_id, "id": paper_id},
    )
    if not row["place"]:
        return ""
    return f"這篇在 {row['total']:,} 篇候選論文中排第 {row['place']:,}。"


_STAGE_TITLES = {"abstract": "看摘要評分", "deep": "讀全文評分", "review": "第二個 AI 再評分"}


def _evaluations(db: Database, paper_id: int, asked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in db.all("SELECT * FROM evaluations WHERE paper_id = ? ORDER BY id", (paper_id,)):
        result = json.loads(row["result"])
        at = _moment(row["created_at"])
        lines = result["reason_zh"].split("\n")
        out.append(
            {
                "at": at,
                "who": AIS.get(row["provider"], row["provider"]),
                "model": row["model"],
                "title": _STAGE_TITLES[row["stage"]],
                "scores": [(FIELDS[key], f"{result[key]:g} / 10") for key in _SCORES],
                "text": lines[0],
                "more": lines[1:],
                "note": None
                if result.get("grounded", True)
                else "引用的句子無法在原文中找到，所以不採用這次評分。",
                "call": _call_at(asked, row["stage"], at),
            }
        )
    return out


def _verdicts(db: Database, paper_id: int, asked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = db.all(
        "SELECT f.*, m.model FROM feedback f LEFT JOIN feedback_models m ON m.feedback_id = f.id "
        "WHERE f.paper_id = ? AND f.rater = 'expert' AND f.worth_reading IS NOT NULL ORDER BY f.id",
        (paper_id,),
    )
    out = []
    for row in rows:
        at = _moment(row["created_at"])
        call = _call_at(asked, "expert", at)
        out.append(
            {
                "at": at,
                "who": call["ai"] if call else "AI 專家",
                "model": row["model"],
                "title": "AI 專家判斷：" + ("值得讀" if row["worth_reading"] else "不值得讀"),
                "state": "yes" if row["worth_reading"] else "no",
                "text": row["reason"] or "",
                "call": call,
            }
        )
    return out


def _call_at(asked: list[dict[str, Any]], purpose: str, at: datetime) -> dict[str, Any] | None:
    """產生這筆結果的呼叫：結果存檔前最後一次成功的。"""
    found = [
        c
        for c in asked
        if c["purpose"] == purpose
        and c["state"] == "ok"
        and c["started"] <= at + timedelta(seconds=1)
        and at - c["started"] <= timedelta(seconds=c["seconds"] + 60)
    ]
    return found[-1] if found else None
