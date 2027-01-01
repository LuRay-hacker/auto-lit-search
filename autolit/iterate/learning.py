"""從標記學習偏好，並回測各種排序。只有統計，不呼叫訂閱模型。"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from autolit.core import (
    Database,
    Preference,
    RankerParams,
    Settings,
    final_scores,
    ranker_version,
)

# 任一類少於這個數量時，偏好模型和回測都不可靠。
MIN_PER_CLASS = 8
_SEED = 20261228
_REPEATS = 10


# 可以用來學習偏好的判斷。舊論文精選全是高分，仍不列入。
TASTE = ("daily", "rescue", "check")


def load_labels(db: Database, purposes: tuple[str, ...] = ("daily",)) -> dict[int, int]:
    """明確標記過的論文，沒有標記不算負評。

    以 AI 專家的判斷為主，使用者自己標記過的以使用者為準。
    回測只用每日推薦與隨機對照。刻意挑選的論文（補選、抽查、舊論文精選）會讓成效失真，
    但補選和抽查仍可用來學習偏好，見 TASTE。
    """
    rows = db.all(
        "SELECT paper_id, worth_reading FROM latest_feedback WHERE worth_reading IS NOT NULL "
        "AND id NOT IN (SELECT feedback_id FROM feedback_models "
        "WHERE purpose NOT IN (SELECT value FROM json_each(?)))",
        (json.dumps(purposes),),
    )
    return {row["paper_id"]: row["worth_reading"] for row in rows}


def user_labels(db: Database) -> dict[int, int]:
    """只有使用者本人的標記。"""
    rows = db.all(
        "SELECT paper_id, worth_reading FROM latest_feedback "
        "WHERE worth_reading IS NOT NULL AND rater = 'user'"
    )
    return {row["paper_id"]: row["worth_reading"] for row in rows}


def raters(db: Database) -> dict[str, int]:
    """目前有效的標記各來自誰。"""
    rows = db.all(
        "SELECT rater, count(*) AS n FROM latest_feedback "
        "WHERE worth_reading IS NOT NULL GROUP BY rater"
    )
    return {row["rater"]: row["n"] for row in rows}


def enough(labels: dict[int, int]) -> bool:
    positive = sum(labels.values())
    return min(positive, len(labels) - positive) >= MIN_PER_CLASS


def load_evaluations(
    db: Database, settings: Settings, paper_ids: list[int]
) -> dict[int, dict[str, Any]]:
    """每篇取主分析模型最新的摘要評估。盲測留下的其他模型結果不算。

    深讀的給分明顯較嚴，混用會讓讀過全文的好論文看起來較差，使回測結果失真。
    """
    wanted = set(paper_ids)
    rows = db.all(
        "SELECT paper_id, result FROM evaluations WHERE stage = 'abstract' "
        "AND provider IN (SELECT value FROM json_each(?)) ORDER BY provider = ?, id",
        (json.dumps(settings.llm.screeners), settings.llm.primary),
    )
    return {r["paper_id"]: json.loads(r["result"]) for r in rows if r["paper_id"] in wanted}


def _model() -> LogisticRegression:
    # 樣本少、維度高，所以用強正則化。
    return LogisticRegression(alpha=2.0, class_weight="balanced", max_iter=1000)


def train(
    vectors: dict[int, np.ndarray], labels: dict[int, int], embedding_model: str
) -> Preference:
    ids = sorted(set(vectors) & set(labels))
    model = _model().fit(np.stack([vectors[i] for i in ids]), [labels[i] for i in ids])
    return Preference(
        embedding_model=embedding_model,
        coef=[round(float(c), 6) for c in model.coef_[0]],
        intercept=float(model.intercept_[0]),
    )


def taste(db: Database, settings: Settings) -> Preference | None:
    """用目前所有判斷學出的偏好。判斷不足時回傳 None。"""
    from autolit import ranking

    labels = load_labels(db, TASTE)
    if not enough(labels):
        return None
    vectors = ranking.embed_papers(db, settings, sorted(labels))
    return train(vectors, labels, settings.embedding.model)


def out_of_fold(vectors: dict[int, np.ndarray], labels: dict[int, int]) -> dict[int, float]:
    """重複五折交叉驗證的偏好分數。每篇的分數都來自沒看過它的模型。"""
    ids = sorted(set(vectors) & set(labels))
    x = np.stack([vectors[i] for i in ids])
    y = np.array([labels[i] for i in ids])
    total = np.zeros(len(ids))
    for repeat in range(_REPEATS):
        folds = StratifiedKFold(5, shuffle=True, random_state=_SEED + repeat)
        for fit, test in folds.split(x, y):
            total[test] += _model().fit(x[fit], y[fit]).decision_function(x[test])
    return dict(zip(ids, (total / _REPEATS).tolist(), strict=True))


def auc(scores: dict[int, float], labels: dict[int, int]) -> dict[str, float] | None:
    """排序準度與 95% 信賴區間。0.5 等於隨機。資料不足時回傳 None。"""
    ids = sorted(set(scores) & set(labels))
    y = np.array([labels[i] for i in ids])
    if min(y.sum(), len(y) - y.sum()) < MIN_PER_CLASS:
        return None
    s = np.array([scores[i] for i in ids])
    rng = np.random.default_rng(_SEED)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    samples = []
    for _ in range(2000):
        pick = np.concatenate(
            [rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        )
        samples.append(roc_auc_score(y[pick], s[pick]))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "auc": round(float(roc_auc_score(y, s)), 3),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
        "n": len(ids),
    }


def evaluate(db: Database, settings: Settings) -> dict[str, Any]:
    from autolit import ranking

    labels = load_labels(db)
    report: dict[str, Any] = {
        "labels": len(labels),
        "raters": raters(db),
        "worth_reading": sum(labels.values()),
        "sufficient": enough(labels),
        "methods": {},
    }
    if not report["sufficient"]:
        report["message"] = (
            f"證據不足：「值得讀」和「不值得讀」各要至少 {MIN_PER_CLASS} 篇才能回測。"
        )
        return report

    ids = sorted(labels)
    # 所有方法用同一批論文，數字才能互相比較。
    evaluations = load_evaluations(db, settings, ids)
    common = {pid: label for pid, label in labels.items() if pid in evaluations}
    vectors = ranking.embed_papers(db, settings, ids)
    methods = dict(ranking.baseline_scores(db, settings, ids))
    if len(set(ids) & set(vectors)) == len(ids):
        methods["preference"] = out_of_fold(vectors, labels)
    report["compared_on"] = len(common)
    if enough(common):
        params = ranker_version(db, "active").params
        methods["current"] = final_scores(
            evaluations, params, _held_out(params, methods.get("preference"))
        )
    else:
        # 評估過的論文太少時，仍可在全部標記上比較其餘方法。
        report["compared_on"], common = len(labels), labels
    report["methods"] = {name: auc(scores, common) for name, scores in methods.items()}
    report["message"] = (
        "AUC 0.5 等於隨機。信賴區間重疊的方法，不能說誰比較好。" if enough(common) else "證據不足"
    )
    return report


def _held_out(params: RankerParams, preference: dict[int, float] | None) -> dict[int, float] | None:
    # 目前版本的偏好模型看過這些標記，回測要改用交叉驗證的分數，否則會高估。
    return preference if params.preference else None
