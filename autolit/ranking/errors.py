"""篩選流程的錯誤。"""


class RankingError(RuntimeError):
    """無法產生推薦或抽樣。訊息可直接顯示給使用者。"""

    code = "no_candidates"


class EmbeddingError(RankingError):
    """本機的 Ollama 沒有啟動、缺少模型或回傳異常。"""

    code = "ollama"
