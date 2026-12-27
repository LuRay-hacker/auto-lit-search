"""用標記集比較不同模型的摘要評估。"""

from __future__ import annotations

from typing import Any

from autolit.core import Database, RankerParams, Settings, final_scores, get_papers
from autolit.iterate import learning


def compare_models(
    db: Database, settings: Settings, roles: tuple[str, ...] = ("primary", "reviewer")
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
