"""篩選流程的錯誤。"""


class RankingError(RuntimeError):
    """無法產生推薦或抽樣。訊息可直接顯示給使用者。"""
