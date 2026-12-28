"""依剩餘額度決定還能做多少。至少留一部分給使用者自己用。"""

from __future__ import annotations

from datetime import UTC, datetime

from autolit.core import LLMError, LLMProvider

# 至少留這麼多額度給使用者。
LEAVE = 0.2
# 實測每篇約用掉的額度，取較高的估計。
DEEP_COST = {"5 小時": 0.03, "每週": 0.005}
ABSTRACT_COST = {"5 小時": 0.002, "每週": 0.0004}
EXPERT_COST = {"5 小時": 0.001, "每週": 0.0003}


def within_quota(
    llm: LLMProvider, wanted: int, cost: dict[str, float], reserved: dict[str, float] | None = None
) -> int:
    """剩餘額度夠做幾篇。reserved 是同一天其他工作還要用的額度。

    查不到額度時不縮減，由模型層決定要不要停止。
    """
    try:
        windows = llm.quota() if hasattr(llm, "quota") else []
    except LLMError:
        windows = []
    for window in windows:
        name = next((name for name in cost if name in window.name), None)
        if name is None:
            continue
        spare = window.remaining - LEAVE
        if "每週" in window.name and window.resets_at:
            # 平均分給重置前的每一天，避免前幾天就用完。
            spare /= max(1, (window.resets_at - datetime.now(UTC)).total_seconds() / 86400)
        spare -= (reserved or {}).get(name, 0)
        wanted = min(wanted, max(0, int(spare / cost[name] + 1e-9)))
    return wanted
