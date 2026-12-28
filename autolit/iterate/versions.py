"""排序版本：提出候選、線上比較、切換與還原。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from scipy.stats import binomtest

from autolit.core import Database, RankerParams, Settings, final_scores, ranker_version
from autolit.iterate import learning

# 只在累積到這個次數時檢定一次。邊看邊決定會提高誤判機率。
COMPARISONS = 60
_INTERVAL = timedelta(days=28)


def activate(db: Database, version_id: int) -> None:
    """切換使用中的版本，也用來還原舊版。"""
    with db.tx():
        if not db.one("SELECT 1 FROM ranker_versions WHERE id = ?", (version_id,)):
            raise ValueError(f"沒有第 {version_id} 版")
        # 比較的對象已經改變，進行中的候選也要結束。
        db.execute("UPDATE ranker_versions SET status = 'retired' WHERE status <> 'retired'")
        db.execute("UPDATE ranker_versions SET status = 'active' WHERE id = ?", (version_id,))


def comparison(db: Database, candidate_id: int) -> dict[str, Any]:
    """統計候選版本的勝負。只計入兩版選擇不同、且已有判斷的論文。

    判斷來自 AI 專家；使用者自己標記過的以使用者為準。
    """
    rows = db.all(
        """
        SELECT r.ranker_version_id = :candidate AS from_candidate, f.worth_reading
        FROM recommendations r
        JOIN runs ON runs.id = r.run_id
        JOIN latest_feedback f ON f.paper_id = r.paper_id
        WHERE json_extract(runs.stats, '$.candidate_version_id') = :candidate
          AND r.slot = 'ranked' AND r.ranker_version_id IS NOT NULL
          AND f.worth_reading IS NOT NULL
        ORDER BY r.run_id, r.position LIMIT :limit
        """,
        {"candidate": candidate_id, "limit": COMPARISONS},
    )
    wins = sum(row["from_candidate"] == row["worth_reading"] for row in rows)
    result = {"comparisons": len(rows), "needed": COMPARISONS, "candidate_wins": wins}
    if len(rows) == COMPARISONS:
        result["p_value"] = float(binomtest(wins, COMPARISONS).pvalue)
        result["candidate_better"] = result["p_value"] < 0.05 and wins * 2 > COMPARISONS
    return result


def advance(db: Database, settings: Settings) -> str:
    """每週呼叫一次：比較完成就決定去留，沒有比較時每月最多提出一個候選。回傳說明。"""
    candidate = ranker_version(db, "candidate")
    if candidate and _outdated(db, candidate.params):
        with db.tx():
            db.execute(
                "UPDATE ranker_versions SET status = 'retired' WHERE id = ?", (candidate.id,)
            )
        return _propose(db, settings, wait=False)
    if candidate:
        result = comparison(db, candidate.id)
        if "p_value" not in result:
            return f"新版比較中：{result['comparisons']}/{COMPARISONS} 次，尚無結論"
        score = f"{result['candidate_wins']}/{COMPARISONS} 勝，p={result['p_value']:.3f}"
        if result["candidate_better"]:
            activate(db, candidate.id)
            return f"已切換到第 {candidate.id} 版（{score}）"
        db.execute("UPDATE ranker_versions SET status = 'retired' WHERE id = ?", (candidate.id,))
        return f"保留舊版，新版沒有明顯較好（{score}）"
    return _propose(db, settings)


def _outdated(db: Database, params: RankerParams) -> bool:
    """候選只學過 AI 專家的判斷，而使用者本人的標記已經夠多時，改從使用者的標記重新學習。"""
    learned = params.preference.raters if params.preference else {}
    return (
        "expert" in learned and "user" not in learned and learning.enough(learning.user_labels(db))
    )


def _propose(db: Database, settings: Settings, *, wait: bool = True) -> str:
    from autolit import ranking

    last = db.one("SELECT max(created_at) FROM ranker_versions WHERE parent_id IS NOT NULL")[0]
    if wait and last and datetime.now(UTC) - datetime.fromisoformat(last) < _INTERVAL:
        return "距離上次提出修改不到 28 天"
    labels = learning.load_labels(db)
    if not learning.enough(labels):
        return f"標記不足，兩類各需至少 {learning.MIN_PER_CLASS} 篇"

    active = ranker_version(db, "active")
    vectors = ranking.embed_papers(db, settings, sorted(labels))
    evaluations = learning.load_evaluations(db, settings, sorted(labels))
    scored = {pid: label for pid, label in labels.items() if pid in evaluations}
    if not learning.enough(scored):
        return "標記過的論文中，已完成評估的太少，無法回測"
    held_out = learning.out_of_fold(vectors, labels)
    trained = learning.train(vectors, labels, settings.embedding.model)
    trained.raters = learning.raters(db)

    def backtest(params: RankerParams) -> float:
        preference = held_out if params.preference else None
        return learning.auc(final_scores(evaluations, params, preference), scored)["auc"]

    current = backtest(active.params)
    best, params, note = max(
        ((backtest(p), p, note) for p, note in _variants(active.params, trained)),
        key=lambda item: item[0],
    )
    if best <= current:
        return f"回測沒有找到更好的設定（目前 AUC {current:.2f}）"
    version = db.execute(
        "INSERT INTO ranker_versions (parent_id, params, note, status) "
        "VALUES (?, ?, ?, 'candidate')",
        (active.id, params.model_dump_json(), f"{note}（回測 AUC {current:.2f} → {best:.2f}）"),
    ).lastrowid
    return f"提出第 {version} 版：{note}，開始與目前版本比較"


def _variants(base: RankerParams, trained: Any) -> list[tuple[RankerParams, str]]:
    """每個候選只改一項，才知道是哪一項造成差異。"""
    liked = base.model_copy(
        update={
            "preference": trained,
            "final_preference_weight": base.final_preference_weight or 1.0,
        }
    )
    novelty = base.novelty_weight
    extension = base.extension_weight
    return [
        (liked, _learned_from(trained.raters)),
        (base.model_copy(update={"novelty_weight": novelty * 2}), "提高方法新穎的權重"),
        (base.model_copy(update={"extension_weight": extension * 2}), "提高延伸空間的權重"),
    ]


def _learned_from(raters: dict[str, int]) -> str:
    if "expert" not in raters:
        return "依你的標記更新個人偏好"
    if "user" not in raters:
        return "依 AI 專家的判斷調整排序"
    return "依你的標記與 AI 專家的判斷調整排序"
