# auto-lit-search

在自己電腦上執行的 AI 論文搜索與推薦系統，開發中。

- [系統規劃與進度](PLAN.md)
- [專案規範](CLAUDE.md)

## 安裝

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 和 Ollama。

```powershell
uv sync
npm install --prefix data/tools @openai/codex@0.180.0
uv run autolit init
uv run autolit doctor
```

`doctor` 會檢查模型工具與剩餘額度。Codex 和 Antigravity 都使用你自己的訂閱帳號登入，不需要 API 金鑰。
