# auto-lit-search

在自己電腦上執行的 AI 論文搜索與推薦系統，開發中。

- [系統規劃與進度](PLAN.md)
- [專案規範](CLAUDE.md)

## 使用

雙擊 `start.cmd` 開啟網頁。也可以使用指令：

| 指令 | 用途 |
|---|---|
| `uv run autolit serve --open` | 開啟網頁 |
| `uv run autolit daily` | 立即執行一次每日流程：少量分析，最多推薦 2 篇 |
| `uv run autolit weekly` | 立即執行一次每週流程：完整分析，推薦 10 篇 |
| `uv run autolit schedule on --mode daily` | 開啟每日自動執行；`--mode weekly` 改為每週，`--at 21:00` 改時間 |
| `uv run autolit schedule off` | 關閉自動執行 |
| `uv run autolit evaluate` | 用標記回測推薦準度 |
| `uv run autolit propose` | 產生研究方向提案 |
| `uv run autolit doctor` | 檢查模型工具與剩餘額度 |

個人設定寫在 `data/config.local.yaml`，格式與 `config/default.yaml` 相同，只需寫要改的項目。`data/` 不會上傳。

## 安裝

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 和 Ollama。

```powershell
uv sync
npm install --prefix data/tools @openai/codex@0.180.0
uv run autolit init
uv run autolit doctor
```

每週流程約需 10 到 15 分鐘，實測最多會用掉 ChatGPT 約六成的 5 小時額度和一成的每週額度，建議避開你正要大量使用 ChatGPT 的時段。額度剩 10% 以下，或無法確認額度時會自動停止，不會動用付費點數，下次執行會從中斷處繼續。想減少用量，可在 `data/config.local.yaml` 調低 `funnel.abstract_keep`（讀全文的篇數，預設 20）。

`doctor` 會檢查模型工具與剩餘額度。Codex 和 Antigravity 都使用你自己的訂閱帳號登入，不需要 API 金鑰。
