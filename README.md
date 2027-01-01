# auto-lit-search

在自己電腦上執行的 AI 論文搜索與推薦系統：每天找論文、讀全文、附理由推薦，並依 AI 專家的判斷改進。

- [系統規劃與進度](PLAN.md)
- [專案規範](CLAUDE.md)

## 安裝

需要 Windows 11、Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 和 [Ollama](https://ollama.com/)。

1. 下載專案，在該資料夾開啟 PowerShell，後面的指令都在這裡執行。沒有 Git 時，也可以在 GitHub 頁面按「Code」再按「Download ZIP」：

   ```powershell
   git clone https://github.com/LuRay-hacker/auto-lit-search.git
   ```

   ```powershell
   cd auto-lit-search
   ```

2. 安裝程式與本地模型。`qwen3:8b` 約 5 GB，用來每週檢查有沒有漏抓論文；不安裝也能用，但補進的論文會比較不準：

   ```powershell
   uv sync
   npm install --prefix data/tools @openai/codex@0.180.0
   ollama pull qwen3-embedding:0.6b
   ollama pull qwen3:8b
   uv run autolit init
   ```

3. 登入 Codex，選擇用 ChatGPT 帳號登入。不要使用 API 金鑰，系統會拒絕按量計費的登入方式：

   ```powershell
   & (Get-ChildItem data/tools -Recurse -Filter codex.exe | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName login
   ```

4. 依[官方說明](https://antigravity.google/docs/cli/install)安裝 Antigravity CLI，執行一次 `agy`，用 Google 帳號登入。它擔任 AI 專家，判斷推薦的論文值不值得讀。不安裝也能推薦，但要在 `data/config.local.yaml` 寫入：

   ```yaml
   llm:
     expert: null
   ```

5. 確認兩個模型都已登入、還有額度：

   ```powershell
   uv run autolit doctor
   ```

日常操作、重新登入與常見問題請看[使用說明](docs/使用說明.md)。

## 第一次使用

產生推薦時 Ollama 要保持開啟，自動執行時也一樣。

1. 執行 `uv run autolit weekly`，抓取論文並產生第一份推薦，約 15 到 20 分鐘。
2. 雙擊 `start.cmd` 開啟網頁看推薦。每篇都有 AI 專家的判斷，你不需要標記；想表達自己的意見時再點，會以你的為準。
3. 執行 `uv run autolit schedule on --mode daily`，之後每天開機登入就會自動分析並推薦，不必固定時間。

關閉 `start.cmd` 開啟的視窗，網頁就會停止，不影響自動推薦。

## 指令

| 指令 | 用途 |
|---|---|
| `uv run autolit serve --open` | 開啟網頁 |
| `uv run autolit daily` | 立即執行一次每日流程：看過新論文的摘要，推薦所有達到門檻的，最多 15 篇 |
| `uv run autolit weekly` | 立即執行一次每週流程：完整分析，推薦 10 篇 |
| `uv run autolit schedule on --mode daily` | 開啟每日自動執行；`--mode weekly` 改為每週 |
| `uv run autolit schedule status` | 查看自動執行的模式與下次檢查時間 |
| `uv run autolit schedule off` | 關閉自動執行 |
| `uv run autolit notify` | 送出一則測試通知。每日流程完成後會自動通知，每天最多一則 |
| `uv run autolit recheck 1` | 重新查核第 1 個研究方向，改寫時保留舊版；`--paper 2611.05720` 可指定要比較的論文 |
| `uv run autolit backup` | 立刻備份資料庫 |
| `uv run autolit recover` | 列出備份；加上檔名或 `latest` 就還原，還原前會保存目前內容 |
| `uv run autolit evaluate` | 用 AI 專家的判斷（和你的標記，若有）回測推薦準度 |
| `uv run autolit judge` | 讓 AI 專家補判斷近期推薦的論文，每日流程會自動執行 |
| `uv run autolit propose` | 產生研究方向提案 |
| `uv run autolit restore 1` | 切回指定的排序版本，編號在「推薦成效」頁 |
| `uv run autolit doctor` | 檢查模型工具與剩餘額度 |

個人設定寫在 `data/config.local.yaml`，格式與 `config/default.yaml` 相同，只需寫要改的項目。`data/` 不會上傳。

## 匯入自己下載的 PDF

有些論文系統不能自動下載，例如 ACM（可免費閱讀，但禁止程式下載）和 IEEE（通常要登入學校帳號）。

1. 在網頁的「匯入 PDF」查看缺全文的推薦論文，點標題到官方頁面下載。
2. 把 PDF 放進 `data/pdf/`，檔名不用改。重新整理頁面就能看到有沒有配對成功。
3. 接下來的每日流程會優先讀其中已推薦的論文，計入每天的全文篇數上限，結果顯示在原本的推薦上。

沒把握的檔案不會硬配，頁面會說明原因；確定是哪一篇時，可以把檔名改成 `paper-編號.pdf`。系統不會移動或刪除你的檔案。

## 系統下載的論文 PDF

系統讀全文時下載的 PDF 會永久保存在 `data/papers/`，檔名是論文標題，不會自動刪除，每篇約 2 MB。只有讀過全文的論文才有，不會替整個論文庫下載。你可以自由開啟或複製；刪掉也不影響系統，因為轉好的文字另外保存。

## 額度與費用

ChatGPT Plus 實測（2026-12-28）：

| 流程 | 時間 | 5 小時額度 | 每週額度 |
|---|---|---|---|
| 每日 | 約 5 分鐘 | 約 13% | 約 2% |
| 每週（含研究方向） | 約 17 分鐘 | 約 46% | 約 7% |

每週流程用量較大，建議避開你正要大量使用 ChatGPT 的時段。想減少用量，可調低 `funnel.abstract_keep`（讀全文的篇數，預設 20）；每日流程則調低 `daily.deep`（預設 5）或 `daily.evaluate`（預設 30）。

ChatGPT 額度用完（帳號有付費點數時是剩 10%）、Gemini 每週額度用完或 5 小時額度剩 10%，或無法確認額度時會自動停止，不會動用付費點數，下次執行會從中斷處繼續。自動執行時，失敗後隔一小時會再試，從中斷處接著做。額度以外的失敗一天最多試 3 次，之後等隔天，或手動執行 `uv run autolit daily`。

每日流程一天執行一次，一天從清晨 5 點算起。電腦開著時約 5 點開始；當時關機或睡眠，就在開機登入或喚醒後 15 分鐘內開始。

## 備份與還原

標記、偏好和推薦紀錄都只在 `data/`。資料庫每天自動備份到 `data/backup/auto/`，但在同一顆硬碟上；想防止硬碟損壞，請自行把 `data/` 複製到其他地方。

1. 執行 `uv run autolit schedule off`，並關閉網頁視窗。
2. 複製整個 `data/` 資料夾到其他地方。不要只複製資料庫檔。
3. 再開啟自動執行。

還原時同樣先關閉兩者，再把整個 `data/` 換回備份的版本。換電腦時，先完成安裝步驟，再放入備份的 `data/`。
