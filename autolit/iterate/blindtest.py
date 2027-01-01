"""用標記集比較不同模型的摘要評估。"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from autolit.core import (
    Database,
    LLMError,
    LLMProvider,
    RankerParams,
    Settings,
    final_scores,
    get_papers,
)
from autolit.iterate import learning


def compare_models(
    db: Database, settings: Settings, roles: tuple[str, ...] = ("primary", "expert")
) -> dict[str, Any]:
    """讓每個模型評估同一批標記過的論文。已評估過的不重複呼叫。"""
    from autolit import llm
    from autolit.ranking.abstract_eval import evaluate_abstracts

    labels = learning.load_labels(db)
    if not learning.enough(labels):
        return {"sufficient": False, "message": f"兩類標記各需至少 {learning.MIN_PER_CLASS} 篇"}
    papers = [p for p in get_papers(db, sorted(labels)) if p.abstract]
    results = {}
    for role in roles:
        model = llm.get_llm(settings, role)
        results[f"{model.name}/{model.model}"] = evaluate_abstracts(db, settings, model, papers)
    common = set.intersection(*(set(r) for r in results.values()))
    scored = {pid: label for pid, label in labels.items() if pid in common}
    return {
        "sufficient": learning.enough(scored),
        "compared_on": len(scored),
        "raters": learning.raters(db),
        "methods": {
            name: learning.auc(
                final_scores({pid: r[pid] for pid in scored}, RankerParams()), scored
            )
            for name, r in results.items()
        },
        "message": "信賴區間重疊時，不能說哪個模型比較好。",
    }


SCALES = ("relevance", "novelty", "extension")


def screen_sample(db: Database, settings: Settings, count: int = 50) -> dict[int, dict[str, Any]]:
    """主分析模型評過的論文，門檻附近的佔一半，其餘由高分到低分隨機抽。同樣的資料抽到同一批。"""
    rows = db.all(
        "SELECT paper_id, result FROM evaluations WHERE id IN (SELECT max(id) FROM evaluations "
        "WHERE stage = 'abstract' AND provider = ? GROUP BY paper_id) ORDER BY paper_id",
        (settings.llm.primary,),
    )
    known = {row["paper_id"]: json.loads(row["result"]) for row in rows}
    least = settings.daily.min_quality
    near = [pid for pid, r in known.items() if abs(r["novelty"] + r["extension"] - least) <= 1]
    pick = random.Random(count)
    chosen = pick.sample(near, min(count // 2, len(near)))
    rest = [pid for pid in known if pid not in chosen]
    chosen += pick.sample(rest, min(count - len(chosen), len(rest)))
    return {pid: known[pid] for pid in chosen}


def compare_screen(
    db: Database, settings: Settings, llm: LLMProvider, known: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """讓初篩模型評估同一批論文，和主分析模型的分數比較。不存進評估結果。"""
    from autolit.core.llm import complete_and_log
    from autolit.ranking import abstract_eval

    papers = get_papers(db, list(known))
    random.Random(0).shuffle(papers)
    found: dict[int, dict[str, Any]] = {}
    errors = []
    for start in range(0, len(papers), abstract_eval.BATCH_SIZE):
        batch = {p.id: p for p in papers[start : start + abstract_eval.BATCH_SIZE]}
        prompt = abstract_eval.build_prompt(settings, list(batch.values()))
        try:
            reply = complete_and_log(
                db, llm, prompt, abstract_eval.SCHEMA, purpose="abstract", papers=batch
            )
        except LLMError as exc:
            errors.append(str(exc)[:200])
            continue
        for item in reply.data["papers"]:
            if item["id"] in batch:
                found[item["id"]] = abstract_eval._to_result(item, batch[item["id"]])
    return agreement(settings, known, found) | {"errors": errors}


def agreement(
    settings: Settings, known: dict[int, dict[str, Any]], found: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """兩個模型的差距。shift 是要加到初篩分數上的值，其餘都是換算後的結果。"""
    ids = [pid for pid in known if pid in found]
    if len(ids) < 2:
        return {"compared": len(ids)}
    shift = {
        key: round(sum(known[pid][key] - found[pid][key] for pid in ids) / len(ids), 2)
        for key in SCALES
    }
    old = [known[pid]["novelty"] + known[pid]["extension"] for pid in ids]
    new = [
        found[pid]["novelty"] + found[pid]["extension"] + shift["novelty"] + shift["extension"]
        for pid in ids
    ]
    least, relevant = settings.daily.min_quality, settings.funnel.min_relevance
    before = [
        q >= least and known[pid]["relevance"] >= relevant for pid, q in zip(ids, old, strict=True)
    ]
    after = [
        q >= least and found[pid]["relevance"] + shift["relevance"] >= relevant
        for pid, q in zip(ids, new, strict=True)
    ]
    return {
        "compared": len(ids),
        "shift": shift,
        "mean_gap": round(sum(abs(a - b) for a, b in zip(old, new, strict=True)) / len(ids), 2),
        "correlation": _correlation(old, new),
        "same_decision": sum(a == b for a, b in zip(before, after, strict=True)),
        "missed": sum(a and not b for a, b in zip(before, after, strict=True)),
        "extra": sum(b and not a for a, b in zip(before, after, strict=True)),
        "ungrounded": sum(not found[pid]["grounded"] for pid in ids),
    }


def _correlation(xs: list[float], ys: list[float]) -> float | None:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    if not spread:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / spread, 2)
