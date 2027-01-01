# 系統規劃

更新日期：2026-12-28

## 1. 目標

| 項目 | 決定 |
|---|---|
| 用途 | 優先找新的研究方向，其次選實驗室報告用的論文 |
| 主題 | RAG 加相鄰主題（檢索、重排序、代理、長上下文、知識圖譜、記憶、評估等） |
| 來源 | AI 頂會頂刊加 arXiv，並標示發表狀態 |
| 「值得讀」 | 延伸研究空間與方法新穎，兩者權重相同；主題相關只當門檻 |
| 產出 | 每日模式依排名推薦達到門檻的新論文，每天最多 15 篇，每週模式每週 10 篇，附繁體中文理由與原文依據 |
| 介面 | 本機網頁，可標記「值得讀／不值得讀」並存進 Zotero |
| 迭代 | 依回饋改進推薦，並提出研究方向；採用與否由使用者決定 |
| 第一版不做 | 自動執行實驗、多人使用、雲端部署、付費 API |

**開發順序的原則：先讓使用者看到第一份推薦，再加深讀、學習和自動化。**

## 2. 架構

```
來源（arXiv／ACL Anthology／paperlists／OpenAlex）
        │ Paper
        ▼
   SQLite（data/autolit.sqlite） ◀──────── 標記、回饋、決定
        │                                      ▲
        ▼                                      │
篩選漏斗：本地初篩 → 摘要評估 → 深讀 → 選 10 篇 ──▶ 本機網頁 ──▶ Zotero
        │                                      ▲
        ▼                                      │
   模型層（Codex／Antigravity／備援）    迭代：學習偏好、比較版本、研究提案
```

### 技術選擇

| 部分 | 選擇 | 理由 |
|---|---|---|
| 語言 | Python 3.12、uv | 所需套件都支援 |
| 資料庫 | SQLite（標準函式庫、FTS5） | 單人使用，不用另架服務，內建 BM25 |
| 向量 | Ollama 的 `qwen3-embedding:0.6b` | 本地免費，不必安裝 PyTorch |
| 偏好學習 | scikit-learn 邏輯迴歸 | 50 筆標記不適合微調大模型 |
| 網頁 | FastAPI、Jinja2、少量原生 JavaScript | 不需要前端建置流程 |
| PDF 文字 | pypdfium2；版面複雜時才考慮 Docling | 授權寬鬆、安裝輕量 |
| 排程 | Windows 工作排程器，登入後與每 15 分鐘檢查，到期就執行 | 電腦不一定整天開著 |

### 模型分工

| 角色 | 預設 | 說明 |
|---|---|---|
| 主分析 | Codex CLI（ChatGPT Plus） | 摘要評估、深讀、最後排序、研究提案 |
| AI 專家 | Antigravity CLI（Google AI Pro） | 推薦後獨立判斷值不值得讀，不影響評分與推薦 |
| 審核員 | Antigravity CLI，Gemini 4 Neon，投入程度 xhigh | 避開掠奪性期刊、研討會與造假的論文 |
| AI 專家的備援 | Antigravity 免費方案的 Gemini Hydrogen、本機的 Gemma | 原本的模型連續多天不能用時才啟用，恢復後自動換回 |

這是起始設定，由 `config/default.yaml` 切換。

初步實測（12 篇摘要、每個模型一次，樣本很小）：

- Codex 用時 37 秒，Antigravity 用時 83 秒，兩者都能分辨離題論文。
- `qwen3:8b` 把 3D 物件偵測、影像生成等離題論文評為高度相關，因此不用它做整批評分。
- 測試期間 Antigravity 的每週剩餘額度由 97% 變為 94%，因此不做整批評分。
- Codex 完成這次測試和一次約 3 萬字的長文測試後，5 小時額度剩 96%，每週額度剩 99%。

盲測結果（2026-12-28，50 篇專家代評，值得讀與不值得讀各 25 篇，只看摘要）：

| 模型 | 與專家判斷的一致程度（AUC） | 95% 信賴區間 |
|---|---|---|
| Codex | 0.90 | 0.81–0.96 |
| Antigravity | 0.90 | 0.79–0.97 |

兩者分不出高下，因此由 Codex 做主分析：Codex 較快、額度消耗較少。專家代評是單一 AI 評審的判斷，這個結果不代表符合使用者的偏好。

已知風險：OpenAI 文件支援以 `codex exec` 執行排程工作，但一般條款禁止「以程式擷取輸出」，尚未找到官方說明兩者如何適用。因此只低量呼叫官方 CLI，並保持模型層可替換。

## 3. 資料來源

| 用途 | 來源 | 備援 |
|---|---|---|
| 每週新論文 | arXiv API | arXiv OAI-PMH |
| ACL、EMNLP、NAACL、EACL、Findings、COLING、LREC | ACL Anthology 的 GitHub XML | OpenAlex |
| ICML、NeurIPS、ICLR、COLM | paperlists（只留本機，未標示授權） | OpenAlex |
| SIGIR、KDD、CIKM、WWW、AAAI、TOIS、TKDE、TMLR、IPM、RecSys、ICTIR、SIGIR-AP、CHIIR 等 | OpenAlex，限定刊物來源 | Semantic Scholar |
| JMLR | 官方網站當期目錄 | 無 |
| ECCV、ECIR | Crossref，摘要向 arXiv 補 | 無 |
| 引用數、發表狀態 | OpenAlex | Semantic Scholar |

**使用規定**（使用者 2026-12-31 要求避免違規爬取，當天逐一核對）：論文資料只從官方 API 或專案公開提供下載的檔案取得，不爬需要登入或禁止程式讀取的網頁。

- arXiv API：書目資料可自由使用，每 3 秒最多一次、同時只有一條連線。網站的 robots.txt 不開放一般爬蟲，API 依[使用條款](https://info.arxiv.org/help/api/tou.html)開放。
- OpenAlex API：免費、不需要金鑰，遵守每日點數上限。
- Crossref API：[公開使用](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/)，條件查詢每秒最多一次。
- ACL Anthology：讀官方 GitHub 的資料檔。2016 年起的論文採 CC BY 4.0。
- paperlists：讀專案公開的下載檔。沒有標示授權，所以只留本機，不公開。
- JMLR：沒有 API，也沒有 robots.txt。只讀官方目錄與符合主題的摘要頁，每秒最多一次。
- 新增來源前，先查使用條款、robots.txt 和流量限制，並把間隔寫進 `http.py`。

**主題規則**：`TopicFilter`（`autolit/sources/base.py`）決定收哪些論文，雲端、電腦和所有來源共用。符合任一項就收：

1. 標題或摘要出現 `topics` 的主題詞，或 `sources.match_phrases` 的詞組。
2. 符合 `sources.match_combined` 任一組：標題有 `title` 的詞、標題或摘要有 `with` 的詞，而且標題沒有 `without` 的詞。`memory`、`retrieval` 太常見，只能用這種方式比對。

`sources` 的規則只影響收錄，不會給模型看。規則要通用，不為個別論文加詞。arXiv 取回四個分類的全部新論文（一週約 3,000 篇、4 次連線）再於本機挑選，不寫另一套查詢語法。

**補抓往年**（使用者 2026-12-31 同意補 2025 年）：OpenAlex 和 ECIR 平常只看近一年。指定更早的日期就會從那天抓起，例如 `uv run autolit fetch --since 2025-01-01 --source openalex --source ecir`。補抓的論文放進舊論文庫，不占每日新論文的名額。IPM 等期刊大多沒有摘要，會用相同標題與第一作者向 arXiv 補；補不到的不會評分。

**經典論文**（使用者 2027-01-01 要求，只要 2024 年以前的經典，不大量補抓）：`sources/classics.py` 依 `data/classics.json` 加入，清單不放進儲存庫。挑選方式是統計論文庫的參考文獻，取共同引用最多的，再補公認的基礎論文，書目逐篇向 arXiv、Crossref、Semantic Scholar 等來源查證。

- 標記記在 `paper_sources`（來源代碼 `classic`），不另開資料表。`excluded_papers` 與 `NOT_CLASSIC` 會排除它們，所以不評分、不審核、不精選，也不進每日推薦。
- 網頁在「舊論文庫」的「經典論文」分頁，依主題與年份排列。
- `uv run autolit classics add` 加入或更新，可以重跑；`remove` 整批移除，使用者標記過的會保留。

**漏抓檢查**（使用者 2026-12-28 詢問會不會漏抓後新增）：每週由 `autolit/iterate/coverage.py` 重看一週份的全部 arXiv 新論文，補進切題但主題規則沒收到的。只用本機模型，不用訂閱額度；每週連線約 4 次。

- 做法：先用向量排序（與已收錄論文的分類器、最接近的切題論文、主題描述，三項相加），前 300 篇再由 Ollama 的 `qwen3:8b` 回答是否切題，以「是」與「否」的機率差距和向量分數合併。直接要它打分數時幾乎都給 9 或 10 分，所以不用分數，也不取代正式評估。
- 本機模型失敗時：單篇失敗先重試一次，仍失敗就整步失敗，不補也不算檢查過，隔天重做；整批超過 10 分鐘也算失敗，不拖住後面的步驟。連續三天失敗後，或沒有安裝、沒有設定模型時，才只用向量，最多補 5 篇，狀態會註明。
- 每次最多補 `coverage.limit` 篇（15 篇），分數還要高於兩成的已收錄論文。補進的算新論文，排在其他新論文後面，只用每天剩下的評估名額（可能要等幾週，狀態會顯示還有幾篇；等超過 60 天就併入舊論文評估），畫面標示「漏抓檢查補上」。已從會議名單收錄、沒有 arXiv 編號的同一篇不會重複補。
- 不會越放越寬：補進的論文不當切題的例子，只有評為離題的會當反例。建議關鍵字只提示，不自動加入。換主要分析模型後，還沒重新評估的論文沿用舊評估；切題的例子不到 20 篇時不連線，也不算檢查過，狀態為部分完成並說明原因，足夠後自動恢復。
- 檢查三天前為止的完整一週。放在舊論文評估之後、備份之前執行，失敗或太慢都不影響推薦與其他步驟，隔天再試。很久沒開機時最多往前四週，一次補一週。arXiv 常在翻頁途中回應 429（2026-12-29 實測），所以抓到的頁保留 14 天，重試時日期範圍不變，從沒抓到的頁接著抓。
- 離線試算（2026-12-01 至 07、18 至 24，共 5,803 篇）：補進 30 篇，由 Claude 讀標題與摘要分類，約 18 篇切題、7 篇相鄰、5 篇離題，另一位審查員獨立分類為 15、10、5 篇；只用向量時約 9 篇切題。規則本身估計收到八成多的切題論文，補進後約九成（粗估）。樣本小，方法也是用同一批調整的，實際效果以狀態頁累計的評估結果為準。
- 限制：只檢查 arXiv，不含會議名單與 OpenAlex。

**審核員**（使用者 2026-12-31 要求）：`autolit/iterate/audit.py` 用 Antigravity 避開掠奪性期刊、掠奪性研討會與造假的論文。使用者指定用最新最好的模型，投入程度至少 high，所以固定用 Gemini 4 Neon（xhigh）。模型不能用時先等，不改用較低的，設定低於 high 會被拒絕。

- 來源審核：發表資料（刊物、出處、DOI 註冊者、網域）相同的論文只問一次，結果是可靠、有疑慮、掠奪性、無法確認。預印本沒有期刊，直接標示。發表資料改變時才重審。
- 內容審核：每篇都審，預印本也審，只審一次。先用 OpenAlex 查撤稿，再由模型看標題與摘要。指出有疑點或造假時，引句必須在原文中找得到，否則重問一次，再不行就算無法判斷。
- 掠奪性、疑似造假、已撤稿的不推薦，也不列入精選（`excluded_papers`）。有疑慮、有疑點、無法確認的只標示。
- 每日流程在推薦前先審新論文，每次最多約 10 分鐘。其餘由每 15 分鐘的排程檢查接著審，不需要 Claude。新論文優先；舊論文會先留下重置前每日流程要用的額度（`budget.bulk_limit`），其餘可以用完。失敗後約一小時再試，審核失敗不影響推薦。
- 限制：期刊的判斷來自模型的既有知識，沒有上網查證。內容只看標題與摘要，不能證明沒有造假。撤稿只查得到 OpenAlex 有收錄、而且有識別碼的論文。

**會議年份**：設定只寫名稱，年份依日期推算：今年與前一年，11 月起加上隔年。名單尚未公開時丟出 `NotFound`，由執行狀態標示，不會每天重抓。

**撤回**：arXiv 沒有撤回欄位，依備註判斷（`says_withdrawn`，2026-12-28 用 300 篇備註含 withdrawn 的論文調整過）。撤回的預印本照樣留在資料庫，但不列入候選，推薦過的在網頁標示。每天補資料時重新核對所有推薦過的 arXiv 論文。

**日期**：已發表論文的日期若是 1 月 1 日，視為只知道年份，只顯示年份，也不用來比較先後。

**發表狀態**

| 值 | 顯示 | 依據 |
|---|---|---|
| `published` | 已正式發表 | 官方論文集、錄取名單，或 OpenAlex 的會議／期刊來源 |
| `claimed` | 作者自稱已錄取 | 只有 arXiv 的 comment 或 journal_ref 提到 |
| `preprint` | 僅預印本 | 以上都沒有 |

paperlists 含被拒絕的投稿，匯入時必須檢查 `status`。

**去重順序**：DOI、去掉版本號的 arXiv ID、ACL ID、正規化標題加第一作者。標題只是相近時不自動合併。識別碼相同但標題不同、其他識別碼又矛盾時，視為來源標錯，不合併。

**禮貌限制**：arXiv 每 3 秒 1 次、單一連線、同一查詢每天只送一次。其他來源遇到 429 要依 `Retry-After` 等待。

**全文取得**

使用者放進 `data/pdf/` 的 PDF 優先，其次依序試：arXiv、ACL Anthology 或來源附的 PDF；OpenAlex 的公開版本；官方論文集（ICML、NeurIPS、ICLR）；arXiv 上標題與第一作者都相同的論文。任一管道暫時失敗時先試其他管道，都沒有才回報失敗。

下載到的 PDF 依使用者 2026-12-31 的要求永久保存在 `data/papers/`，以標題當檔名，不自動刪除。`data/cache/` 裡的其他暫存檔 30 天沒用到就清掉，但不刪 PDF。

- 2026-12-28 檢查 2,511 篇：約 88% 有可自動取得的全文。ACL 系列、arXiv、AAAI、IJCAI 為 100%，ICML、ICLR、NeurIPS 2025 為 98% 以上。這是依網址與標題比對估計，各網站只抽樣下載。
- ACM（SIGIR、CIKM、KDD、WWW、WSDM、TOIS）自 2026 年起開放免費閱讀，但[使用政策](https://libraries.acm.org/digital-library/policies)禁止用程式下載，因此不連線，只能由使用者手動開啟。
- 匯入的 PDF 用開頭的標題加作者（或 DOI）配對，不確定就不配，在「匯入 PDF」頁列出原因。這些論文優先讀，但仍計入全文名額；已推薦過、當時只看摘要的也會補讀，結果顯示在原推薦上。
- OpenReview 需要人工驗證，不嘗試下載。NeurIPS 2026 官方論文集在檢查時尚未公開，公開後會自動採用。
- 不用 Unpaywall（需要聯絡信箱）。試過 Semantic Scholar，查 333 個 DOI 大多只得到出版社連結，因此不採用。

**雲端每日抓取**

`.github/workflows/daily-papers.yml` 每天在 GitHub Actions 重用 `sources.fetch`，把結果放到公開的 Release `cloud-data`；電腦端用 `autolit.sources.cloud.fetch_cloud(db, settings) -> FetchReport` 取回。格式寫在 `autolit/sources/cloud.py`。

- 只公開 arXiv（每天）和 OpenAlex（每 7 天）的書目資料，只用 `config/default.yaml` 的主題詞。沒有授權標示的名單、標記、偏好和提案一律不放。
- 雲端不呼叫模型，也不放 ChatGPT 登入或任何金鑰。
- 排在台灣時間 16:17、19:17、22:17、01:17，每次 arXiv 更新只抓一次，其餘略過。GitHub 第一晚（2026-12-29）延後 7 小時以上才執行，因此提早並分散排定。
- 新的一批會分批進入 arXiv API：2026-12-29 實測，12:46 只有部分，13:25 仍未到齊。雲端等 16:00 後才抓；太早抓到的部分，之後重看時會補齊。
- arXiv 在美東週日到週四晚上 8 點公布新論文（台灣週一到週五早上，冬季 9 點、夏季 8 點），API 在美東午夜更新（台灣冬季 13:00、夏季 12:00）。所以早上開機拿到的是前一天公布的一批，由電腦補抓也不會更新；週日和週一早上通常沒有新論文。
- 每次重看前 7 天，漏跑時從上次成功的日期補起。檔案保留 60 天。
- `fetch_cloud` 的 `errors` 有 `arxiv` 時，代表雲端缺日期、超過 2 天沒更新，或還沒抓到 arXiv 最近一次更新，改由電腦直接抓 arXiv。因此不論幾點開機，都能拿到當時最新的論文。
- 公開專案 60 天沒有活動時，GitHub 會停用排程。官方沒有說明更新 Release 算不算活動，因此不假設會自動延續；停用後到 Actions 頁面按「Enable workflow」即可恢復，期間由電腦直接抓取。

## 4. 篩選漏斗

推薦機制調研以每週 1,000 篇估算，但來源實測每週新論文約 126 篇。因此候選池改為「本週新論文加上尚未推薦的頂會論文」，並縮小每層數量：

| 層 | 數量 | 方法 |
|---|---|---|
| 候選池 | 每週新增約 126 篇，加頂會存量約 1,000 篇 | 關鍵字與分類 |
| 本地初篩後留下 | 60 篇 | BM25、向量相似度、偏好分數，以倒數排名融合（RRF） |
| 摘要評估後留下 | 20 篇 | 主分析模型，每批 10 篇；其中 4 個名額留給主題較遠者 |
| 深讀後留下 | 12 篇 | 對 20 篇讀全文，並與資料庫中相近的既有論文比較 |
| 推薦 | 10 篇 | 新穎與延伸空間各自排名後等權合併，再套用多樣性限制。同分時先比主題相關度，再比本地初篩分數 |

估計每週主分析約 30 次呼叫：摘要評估 6 次、深讀 20 次、排序 3 次、其他 1 次。已評估過且提示版本相同的論文不重算。沒有合法免費全文的論文沿用摘要評估，不直接淘汰，但分數會依同時有兩種評分的論文換算成深讀的尺度。回測只用摘要評估，不混用兩種尺度。

實測一次完整流程約 10 到 15 分鐘。深讀 20 篇那次，ChatGPT 的 5 小時額度由 80% 降到 21%，每週額度由 97% 降到 88%。同時還有其他工作在用，所以這是上限估計。

**模型與投入程度**（使用者 2026-12-28 指定使用各訂閱最新的模型，投入程度依工作調整）設定在 `llm.models` 與 `llm.effort`，實測結果如下：

- ChatGPT 做主要分析。摘要評估比較 67 篇，低、中、高的評分相關係數都在 0.90 以上，所以用低；全文精讀比較 6 篇，低與中最多差 1 分，也用低。研究提案還沒比較，先維持低。
- **不再複查**（使用者 2026-12-29 決定）：評分、讀全文與把關全部由 ChatGPT 負責，Gemini 只做 AI 專家。舊紀錄裡的複查評分與步驟保留，介面照常顯示，但不當成問題。
- Gemini Neon（中）做 AI 專家。50 篇校準論文中，與原本專家標記一致的比例，Neon 為 86%，Carbon 為 78%。Neon 判斷值得讀的較多（26 篇，Carbon 16 篇），所以先前每日判斷的論文會用 Neon 重新判斷，不混用兩套標準。原紀錄保留，最初 50 篇校準標記不變。
- 設定的模型停用時依序改用 `backup_models`，都沒有時用官方清單的第一個，並記錄在狀態中。額度用完時不換模型，因為 Gemini 各模型共用額度。
- **AI 專家的備援**（`expert_backups`）：同一個模型連續失敗滿 2 天（額度不足滿 8 天）才改用下一個，每隔 7 天再試一次原本的，成功就換回。CLI 整個不見時直接用下一個。備用模型只判斷新的論文，不重判先前的。只換一兩天的問題照常等待，之後補判斷。50 篇校準論文中，和 Neon 判斷相同的比例：Hydrogen 92%、Helium 84%、Carbon 80%、本機 `gemma4:12b` 70%、ChatGPT（低或中）74%。ChatGPT 判斷值得讀的偏多（39 篇，Neon 26 篇），而且會變成自己審自己，所以不用它當備援。Hydrogen 在免費方案能不能用，只有第三方文章的說法，尚未用免費帳號實測。
- **Codex CLI 自動更新**（`autolit/llm/update.py`）：每 7 天檢查一次，只用公開滿 3 天的正式版。新版裝在 `data/tools/codex-<版本>`，通過登入方式、額度、模型清單和一次小型呼叫才換上；測試中的任何錯誤都算不合格，記下版本並刪掉，繼續用舊版。明確讀到額度不足時先不下載，隔天再試；讀不到時照樣下載，由新版自己測試。推薦因 Codex 失敗（額度用完、沒登入、沒網路除外）時也立刻檢查一次，不等 7 天，每天最多一次，這時剛公開的版本也可以用。換上後，下一次排程檢查就重跑當天的推薦。只在每日流程的最後執行，並持有執行鎖。換上後 7 天內一次都沒成功、卻有額度以外的失敗時，下次流程開始前換回舊版。保留目前、前一版和最初安裝的版本，等待測試的新版最多 1 份。帳號是空的或 API 金鑰才算沒登入；認不出的類型算格式錯誤，照樣停止呼叫，但會找新版。Antigravity CLI 由 Google 自動更新。
- 出現新模型只提醒，不自動更換。日後更換主要分析模型時，既有評估不重做：新模型重評 30 篇，再依差距把舊分數換算到新尺度。

**每日模式**（使用者 2026-12-28 提出，同日改為「有多少新的就推薦多少」）與每週模式共用同一套流程，改變的是名額：

| 項目 | 每日上限 | 說明 |
|---|---|---|
| 新評估摘要 | 30 篇，積壓時 60 篇 | 最近 4 天發布的由新到舊，更早的依初篩分數。處理不完的留到隔天，例如剛公布的會議名單會分幾天看完。還沒評估的會一直等到輪到為止（上限 60 天，之後改由舊論文庫補看），評估後再保留 7 天 |
| 新讀全文 | 5 篇 | 先給新論文。依剩餘額度自動減少，至少留 20% 給使用者 |
| 推薦 | 15 篇 | 只推薦新論文。達到門檻的依排名推薦，每天最多 15 篇，不限主題與團隊。沒有達標的就是 0 篇，不用舊論文補 |

- 「新論文」是 `papers.backlog = 0` 的論文，不分預印本或正式發表，規則見「新舊分區」。
- 門檻是新穎加延伸空間滿 15.5 分（滿分 20），以 ChatGPT 的評分計算，沒讀全文的先換算成深讀的尺度。以前是和複查平均後滿 15 分；ChatGPT 單獨評分平均高約 1.2 分，所以依兩天的資料調整，讓通過的篇數相近。不為湊數降低門檻，所以有些天可能是 0 篇。
- 達到門檻但名額已滿的，`run_candidates.reason` 記為 `ranking.pipeline.SLOTS_FULL`，和分數不足、太相似、已撤回分開。`ranking.pipeline.over_limit(db, run_ids)` 列出這些執行的這類論文，每次執行每篇一筆（`run_id`、`paper_id`），排名前面的先列。它們接下來 7 天仍是候選，之後已推薦或補選的會自動排除。
- 全文名額以外的新論文只依摘要推薦，分數先換算成深讀的尺度，引句的 `source` 是 `abstract`。沒選上的之後有名額時補讀。
- 評估過而沒選上的留作候補，不重複呼叫模型。增減主題詞不會讓既有評估失效，改主題描述或評分提示才會重新評估。
- **AI 專家補選**：未滿門檻的論文中也有少數值得讀，2026-12-28 抽查時 13、14 分的 27 篇有 6 篇，12 分以下的沒有。所以每天請專家多看最多 5 篇差 2 分以內的新論文（沒讀全文的依 `runs.stats.abstract_shift` 換算後再比），分數高的先看，認為值得讀的補進當天的推薦，總數仍不超過 15 篇；看不完的隔天再看。隨機對照剛好抽到這類論文而且值得讀時，也補進推薦，但用途仍記為 `daily`。滿 50 篇後，值得讀的低於 10% 就停止。補選不列入排序回測、版本比較與推薦成效，但可以用來學習偏好；成效用 `expert.rescue_stats` 另外統計。
- **舊論文庫**獨立進行，不占每日推薦的名額，也不進每日推薦：
  - 每天評估 140 篇摘要（`backlog.daily`）。每日流程先做一批，之後約每小時再做一批，每批最多 50 篇，避免一次用掉 5 小時額度。
  - 每天的篇數依每週額度調整：先留下使用者的 20%、使用者平常的用量，以及重置前每天新論文的摘要與全文，剩下的才平均分給每一天。系統一週的總用量不超過 50%。不足時放慢舊論文，不減少新論文。
  - **全速模式**（`backlog.fast`，使用者 2026-12-29 要求盡快看完）：不受上面的篇數與 50% 限制，也不替使用者留 20%。每週留下重置前每天新論文的用量，其餘都用來看舊論文。5 小時額度若在隔天清晨 5 點前不會重置，也先留下新論文的份。每 15 分鐘的排程檢查會連續做最多 10 分鐘，額度用完就等恢復。專家判斷的篇數不限（使用者 2027-01-01 要求，`backlog.judge`），摘要都看完後仍由排程檢查接著判斷，仍受 Gemini 剩餘額度限制。看完一週後，新論文的額度分配自動恢復原樣。用實測用量模擬三週：使用者自己沒在用時，新論文每天都做得完；用得多時會順延幾天，之後補完。
  - 使用者標成「稍後讀」的最先，其次是較新的年份，同一年依關鍵字、語意與「從判斷學到的偏好」合併排名。
  - 同一批的其他論文成功、只有某篇沒有結果，才算那篇失敗；累積三天就不再試。模型、網路或額度的問題會讓整批失敗，不計入。
  - 看完後沒有工作，自動停止，之後每天只處理新論文。
- **舊論文精選**要通過兩關：摘要評分達 `backlog.min_quality`（17 分，使用者 2026-12-31 由 18 分調低），再由 AI 專家判斷值得讀。專家看不到評分；Gemini 額度不足時順延，每日新論文優先。這些判斷存在 `feedback`，但全是高分論文，所以不用來回測排序或學習偏好。低分抽查（`check`）也不列入。
- 進度（2026-12-28）：還有 4,035 篇沒評估。實測 47 篇摘要約用掉 ChatGPT 每週額度的 2%，12 篇全文約 3%（讀數只到整數，誤差大）。新論文每天都用滿名額時，每天只能評估約 55 到 60 篇舊論文；新論文較少時會增加，最多 140 篇。預計完成日期以狀態顯示的為準。用副本模擬，精選約 350 到 380 篇。
- 偏好分數與 AI 專家判斷的一致程度為 AUC 0.82（77 篇，交叉驗證），但對另外 107 篇，只能勉強預測主分析模型會不會給過（0.56，信賴區間含 0.5）。樣本小、兩者標準不同，所以只當三個排名之一，不單獨使用。
- 一天從清晨 5 點算起，每天一次。到期後，登入或喚醒並連上網路就執行，不等固定時間。失敗後隔一小時才由排程重試，額度以外的失敗一天最多 3 次。
- 關機多天後只補跑一次、一天的量。先取回雲端結果，雲端有缺漏時由電腦直接抓；雲端沒有的來源每週抓一次。
- 推薦紀錄的 `runs.stats` 另有 `new_arxiv`（這次新收錄的 arXiv 論文數）與 `new_waiting`（留到隔天評估的新論文數）。
- 實測一次（2026-12-28）：評估 30 篇摘要、讀 5 篇全文、推薦 14 篇，約 5 分鐘。ChatGPT 5 小時額度用 13%、每週額度用 2%；Gemini 每週額度用 4%。
- 研究提案仍是每月一次，失敗後隔一週才重試。
- 執行紀錄的 `runs.kind` 是 `daily` 或 `weekly`；推薦紀錄的 `runs.stats.mode` 為 `daily` 時代表每日清單。

**第一份清單**只做到摘要評估，不等深讀，畫面標示「依摘要推薦」。

**評分欄位**

- `relevance`：0–10，低於門檻就淘汰。
- `novelty`：與最接近的既有論文相比，差在目的、機制、評估或應用領域；分成新機制、新組合、新場景、參數調整。
- `extension`：五項各 0–2 分，分別是明確限制、可驗證的下一步、尚未看到直接解法、資源可取得、個人或實驗室可執行。
- 每項都附原文引句。程式確認引句存在，找不到就重做一次，再失敗則標示「依據不足」。
- 引用數只顯示，不加分。

**多樣性**：8 篇依排序，2 篇探索；同一主題群最多 3 篇，同一團隊最多 2 篇；避開與近 8 週推薦過度相似者。每篇標明「符合偏好」或「刻意探索」。

## 5. 迭代機制

1. **校準**：標記 50 篇，由 AI 專家判斷；20 篇高分、15 篇門檻附近、15 篇一般候選。標記前不顯示系統分數。
2. **每次推薦後**：AI 專家自動判斷，不需要使用者標記。沒有判斷不算負評。
3. **每月**：最多提出一項修改，例如檢索詞、權重或提示，存成新的 `ranker_version`。
4. **回測**：重複五折交叉驗證，與隨機、BM25、純向量三個基準比較。
5. **線上比較**：新舊版本輪流選文，畫面不顯示來源。兩版都會選的論文不計；其餘每篇標記算一次比較：值得讀算選它的版本勝，不值得讀算另一版勝。累積 60 次後做一次雙尾符號檢定，p < 0.05 且新版勝出才切換，否則保留舊版。判斷來自 AI 專家，不必等使用者。
6. **還原**：舊版本保留，可一鍵切回。

50 筆標記只能找出明顯失敗，無法證明兩個接近的版本誰比較好，介面要如實顯示。

**研究提案**每月 3 個，每個都包含：

- 至少 3 篇支持論文和限制原文。
- 兩輪反證檢索：第一輪用不同說法、任務名稱和語意相近度，第二輪依第一輪最強的反對理由再查。兩輪都加入引用依據論文或最接近論文的後續研究（Semantic Scholar 免費介面，不用金鑰）。arXiv 查詢失敗會補查，仍失敗就標明範圍較小。
- 讀過依據論文和最接近 3 篇的全文摘錄後改寫。假設由定義就能推出、無法從可得資料判斷、已有解法，或沒有任何一篇直接支持時，都不顯示。
- 最接近的研究與差異。
- 最小可行實驗、所需資源、可能失敗的原因。
- 使用者決定：採用、保留或否決，並可寫理由。提過的方向會交給模型，避免重複提出。

**標記來源**：`feedback.rater` 區分使用者本人（`user`）與專家代評（`expert`，AI 專家的判斷）。使用者在 2026-12-28 指示：不做人工標記，直接參考 AI 專家。

- 最初 50 篇（`context='calibration'`）由 Claude 在看不到系統評分的情況下標記。
- 之後每次推薦（`context='weekly'`）由 `autolit/iterate/expert.py` 自動判斷：使用 `llm.expert` 設定的模型，只看標題與摘要，看不到系統評分、排名或哪些是推薦的（日後若改讀全文，會另加欄位標明，介面目前可以假設只看摘要）；每次另從當天第一次評估、沒有推薦的新論文隨機抽 2 篇當對照（在補選之前抽，不看之前留下的，抽樣才不會偏向低分）。也可以執行 `uv run autolit judge` 補做。
- 用那 50 篇檢查這位專家：41 篇結論相同（82%，Cohen's kappa 0.64）。它的標準是參考那 50 篇寫成的，所以數字可能偏樂觀。
- 限制：2026-12-29 以前，同一個模型也參與複查評分，所以那段期間的線上比較不是完全獨立的驗證。之後評分與判斷分屬不同模型。

- `latest_feedback` 每篇只有一列。使用者有判斷時一律以使用者為準，不論先後；使用者沒有判斷時才用專家的。
- 專家判斷用於學習、回測、線上比較和提案。介面要標明來源，不能稱為使用者的偏好。
- 候選版本只學過專家標記，而使用者的標記已足夠（兩類各 8 篇）時，淘汰該候選並重新學習。
- AI 專家認為值得讀的論文仍可推薦給使用者，不值得讀的不再推薦。
- 使用者標成「稍後讀」或「已讀」的論文代表已經看到，不再推薦；閱讀狀態不算值得讀的判斷，不影響偏好學習。

模型不能自行判定提案「新穎」並直接通過。

## 6. 模組與分工

共用部分完成後，M1 到 M4 可以同時進行。M5 需要 M2 的評分格式，但可以先用假資料開發。

| 模組 | 路徑 | 負責內容 | 依賴 |
|---|---|---|---|
| M0 共用 | `autolit/core/`、`autolit/cli.py`、`config/`、`pyproject.toml`、`tests/core/` | 資料模型、資料庫、設定、去重寫入、模型介面、假模型、指令入口 | 無 |
| M1 來源 | `autolit/sources/`、`tests/sources/` | 抓取、解析、發表狀態、OpenAlex 補資料、全文取得 | M0 |
| M2 篩選 | `autolit/ranking/`、`tests/ranking/` | 向量、初篩、摘要評估、深讀、選文 | M0 |
| M3 模型 | `autolit/llm/`、`tests/llm/` | Codex、Antigravity、備援、逾時、額度與用量紀錄 | M0 |
| M4 介面 | `autolit/web/`、`tests/web/` | 推薦、標記、紀錄、提案頁面，Zotero 寫入與 RIS 匯出 | M0 |
| M5 迭代 | `autolit/iterate/`、`tests/iterate/` | 偏好學習、回測、版本比較、研究提案、每週流程與排程 | M0、M2 |

**初篩改由 Gemini 做**（使用者 2027-01-01 要求，`llm.screen`，預設不啟用）：

- 新論文有幾篇就看幾篇，只受 Gemini 額度限制。額度不足時排隊，不改用 ChatGPT；只有連續多天不能用（例如訂閱結束）才由主分析模型接手。全文細讀仍由 ChatGPT 每天讀 5 篇。
- 分數先加上 `llm.screen_shift` 換算成 ChatGPT 的尺度才存檔，原始分數留在 `raw`。同一篇兩邊都評過時，以 ChatGPT 為準。
- 切換前執行 `uv run autolit compare-screen --effort medium --effort high`，用同一批 50 篇 ChatGPT 評過的論文比較。差距不大才切換，並把結果的 `shift` 填進設定，用實測用量校正 `budget.SCREEN_COST`。
- 切換後每週由 ChatGPT 重評 10 篇最接近門檻、被篩掉的新論文（`iterate/spot_check.py`）。達到門檻的隔天會重新考慮；連續四次沒有漏掉時改成四週一次。

**暫停某個模型**（使用者 2027-01-01 要求）：在 `data/config.local.yaml` 的 `llm` 寫 `paused: [codex]`，系統就完全不執行它的程式，包含查額度、更新與修復。每日推薦照常產生，但只用已完成的評估，不讀新全文；新摘要、方向追蹤、重新查核與研究提案排隊。刪掉那一行就恢復。

### 入口函式

模組之間只透過資料庫和下列函式互動。型別定義在 `autolit/core/`。

```python
# M1
autolit.sources.fetch(db, settings, *, since: date | None, sources: list[str] | None) -> FetchReport
autolit.sources.enrich(db, settings, paper_ids: list[int]) -> int
autolit.sources.recheck_withdrawn(db, settings) -> None  # 重新核對推薦過的 arXiv 論文
autolit.sources.get_fulltext(db, settings, paper_id: int) -> str | None

# M2
autolit.ranking.recommend(db, settings, llm, *, depth: Literal["abstract", "deep"], limit: int = 10, daily: bool = False, taste: Preference | None = None) -> int  # run_id
autolit.ranking.calibration_sample(db, settings, n: int = 50) -> list[int]                         # paper_id
autolit.ranking.baseline_scores(db, settings, paper_ids: list[int]) -> dict[str, dict[int, float]]  # bm25、vector

# M3
autolit.llm.get_llm(settings, role: Literal["primary", "expert", "fallback"]) -> LLMProvider

# M4
autolit.web.create_app(settings) -> FastAPI

# M5
autolit.iterate.run_weekly(settings, mode: Literal["daily", "weekly"] = "weekly") -> int  # run_id
autolit.iterate.evaluate(db, settings) -> dict                    # sufficient、message、raters、methods（AUC 與信賴區間）
autolit.iterate.comparison(db, candidate_id) -> dict              # comparisons、needed、candidate_wins
autolit.iterate.activate(db, version_id) -> None                  # 切換或還原排序版本
autolit.iterate.propose_directions(db, settings, llm, n: int = 3) -> list[int]  # proposal_id
```

### 資料表約定

資料表定義在 `autolit/core/schema.py`。讀取不限模組，寫入依下表：

| 資料表 | 寫入者 | 約定 |
|---|---|---|
| `papers`、`paper_sources` | M1，只透過 `upsert_paper` | 不直接寫 SQL，避免繞過去重 |
| `papers.backlog` | `upsert_paper` 在第一次收錄時決定 | 0 是每日新論文，1 是舊論文庫，之後不變。規則見下方「新舊分區」 |
| `list_checks` | `sources` | 各會議名單何時查過還沒公開、何時第一次抓到內容 |
| `evaluation_failures` | `ranking.backlog` | 舊論文評估失敗的天數 |
| `feedback_models` | `iterate.expert` | 專家的每筆判斷使用的模型與用途（`daily`、`rescue` 補選、`backlog` 舊論文精選、`check` 抽查） |
| `coverage_papers` | `iterate.coverage` | 漏抓檢查補進的論文，`near_id` 是當時最接近的切題論文 |
| `venue_audits`、`paper_audits` | `iterate.audit` | 每篇論文的來源審核與內容審核，見「審核員」 |
| `embeddings` | M2 | `vector` 是 float32、已正規化的位元組 |
| `runs`、`run_candidates`、`recommendations` | M2 | 淘汰時 `kept = 0` 並寫 `reason` |
| `evaluations` | M2 | `result` 含 `relevance`、`novelty`、`extension`（0–10 整數）、`reason_zh`、`evidence`。`reason_zh` 是三行：白話說明、論文做了什麼、系統推測的延伸方向（舊資料只有一行） |
| `calibration_items` | M2 | 介面依 `position` 顯示，標記完成前不顯示分數與 `stratum` |
| `feedback` | M4 | 只新增不修改；`rater` 是 `user` 或 `expert`，每次寫入該標記者對該論文的完整狀態 |
| `proposals` | M5 新增，M4 更新 `status`、`user_note`、`decided_at` | 新增時一律是 `pending` |
| `proposal_matches` | M5 | 每日追蹤的判定，同一組只判定一次。`relation`：`solves`（已直接解決）、`partial`（部分重疊）、`related`（只是相關）、`unrelated`。只有前兩種需要提醒使用者 |
| `proposal_revisions` | M5 | 重新查核改寫前的舊版 `title` 與 `body` |
| `ranker_versions` | M5 | 同時只有一個 `active` |
| `llm_calls` | M0 的 `complete_and_log` | 各模組一律透過它呼叫模型 |

**新舊分區**（使用者 2026-12-28 提出）：`papers.backlog` 為 0 是「每日新論文」，為 1 是「舊論文庫」。第一次收錄時決定，預印本後來正式發表也不換區。

- 收錄時發布未滿 30 天是新論文，不分預印本或正式發表。日期不明的預印本也算。由雲端抓取的以雲端抓到的日期計算，電腦很久沒開也不會錯過。
- 剛公布的會議名單是新論文：系統先前查過、確定還沒公開或只有投稿名單，之後才抓到錄取結果。第一次抓到後 14 天內補齊的也算。TACL、CL、JMLR 陸續刊登的也算新論文。
- 其他都是舊論文，例如擴充主題或新增來源時補抓到的論文，以及已從其他來源收錄過的會議。第一次抓到不代表剛公布。
- 每日推薦只選新論文，沒有達標的就是 0 篇。舊論文只評估摘要，不進每日推薦。
- 「舊論文精選」由網頁列出 `backlog = 1`、通過上述兩關的論文。條件同時寫在 `web.library` 與 `ranking.backlog.to_judge`，要一起修改。

**排序版本**：參數型別是 `autolit.core.RankerParams`，偏好係數也存在版本裡，還原舊版時會一起還原。最後排序一律使用 `autolit.core` 的 `ranker_version`、`final_scores` 與 `interleave`，回測才會和正式推薦一致。有 `candidate` 版本時，8 個排序名額用 `interleave` 產生，`runs.stats` 記錄 `candidate_version_id`；`recommendations.ranker_version_id` 記錄選文版本，兩版都選或屬於探索名額時為 `NULL`。

`evidence` 在 `evaluations` 和 `recommendations` 中格式相同：`[{"quote": "原文引句", "source": "abstract" 或 "fulltext"}]`。引句用 `quote_in_text` 核對。

**執行狀態**：`runs.kind` 為 `daily` 或 `weekly` 的紀錄，在 `runs.stats.status` 放整理過的狀態，供網頁和通知使用。由 `autolit/iterate/status.py` 寫入，每完成一步更新一次，流程失敗時也會寫。網頁只讀這個欄位，不解析 `stats.steps` 的錯誤文字。舊紀錄沒有這個欄位，要能容忍。

```json
{
  "version": 1,
  "updated_at": "2026-12-29T00:10:00Z",
  "sources": {
    "arxiv": {"state": "ok", "last_success": "2026-12-29", "code": null, "message": null},
    "acl:emnlp-2026": {"state": "not_published", "last_success": null, "code": "not_published", "message": "…"}
  },
  "steps": {
    "recommend": {"state": "ok", "code": null, "message": null},
    "expert": {"state": "failed", "code": "quota", "message": "Gemini 每週額度剩 9%…"}
  },
  "quota": [{"provider": "codex", "window": "ChatGPT 5 小時", "remaining": 0.84, "resets_at": "2026-12-29T05:00:00Z"}],
  "backlog": {"remaining": 3895, "evaluated": 140, "limit": 140, "code": null, "days_left": 28, "finish_on": "2027-01-26"},
  "models": [{"role": "primary", "provider": "codex", "model": "gpt-6.3-astra", "configured": "gpt-6.3-astra", "fallback": false, "new_models": []}]
}
```

- `sources` 的鍵是抓取工作名稱（`arxiv`、`openalex`、`jmlr`、`eccv`、`acl:<會議>`、`paperlists:<會議>`）。`state`：`ok`、`failed`、`not_published`（名單尚未公開，或該年沒有舉辦，不算失敗）、`not_due`（這次沒輪到，每週才抓一次）。沒輪到的日子，尚未公開的名單沿用上次的 `not_published`。`last_success` 是最後成功的日期，從未成功時為 `null`。曾經成功過的來源突然找不到檔案，算 `failed`。
- `steps` 的鍵依序是 `fetch`（抓取）、`versions`（版本比較）、`recommend`（推薦）、`enrich`（補資料）、`expert`（AI 專家）、`follow_up`（研究方向追蹤）、`recheck`（有論文可能已解決研究方向時，自動重查）、`proposals`（研究提案）、`backlog`（評估舊論文，當天之後的批次也更新這裡）、`coverage`（漏抓檢查，每週一次）、`backup`（備份）、`notify`（Windows 通知，只有排程執行才會送）。2026-12-29 以前的紀錄另有 `review`（複查）。`state`：`ok`、`partial`（部分完成）、`failed`、`skipped`（這次不需要做）、`pending`（還沒做到，或前面的步驟失敗）。功能尚未完成時不會出現那個鍵。
- `code`：`quota`（額度低於保留線）、`quota_unknown`（讀不到額度，為避免費用而停止）、`network`（連線或來源問題）、`model`（模型失敗或輸出不合格）、`login`（沒有登入或登入過期）、`ollama`（本機向量服務沒有啟動或缺少模型）、`few_examples`（切題的例子太少，還不能做漏抓檢查）、`no_candidates`（沒有可推薦的論文）、`storage`（磁碟或檔案問題）、`not_published`、`not_due`、`not_configured`、`internal`（其他錯誤）。`message` 是可以直接顯示的說明，成功時為 `null`。
- `quota.remaining` 是 0 到 1，在流程結束時讀取；讀不到就沒有那一筆。
- `models` 是各角色目前的模型：`fallback` 為真代表設定的模型不能用、改用備用的；`new_models` 是命令列工具列出、但設定裡還沒看過的模型。
- `backlog` 是舊論文庫：`remaining` 還沒評估摘要的篇數、`evaluated` 今天評估幾篇、`limit` 依額度算出的今天名額、`code` 名額被縮減或中斷的原因、`days_left` 與 `finish_on` 是預計還要幾天與完成日期（有三天以上紀錄時依最近一週的實際速度）。看完後 `remaining`、`limit`、`days_left` 都是 0。
- `coverage` 是漏抓檢查，還沒檢查過時為 `null`：最近一次的 `since`、`until`、`checked`（看過幾篇）、`caught`（規則收到幾篇）、`added`（補進幾篇）、`note`（有需要說明的才有）與 `suggestions`（`[{term, papers, weekly}]`），以及累計的 `total_added`、`waiting`（排隊等待評估）、`judged`（已評估）、`relevant`（切題）。`caught_judged` 與 `caught_relevant` 是同一段期間規則收到的論文。只在檢查完成與流程結束時重算，其他時候沿用上次的。

**通知**：排程執行後送出一則 Windows 內建通知，每天最多一則。成功時寫推薦篇數與 AI 專家認為值得讀的篇數；失敗時先等自動重試，當天不再重試或超過 3 小時仍未完成才通知原因。點開會執行 `serve --open`：網頁沒開就先啟動，再開啟瀏覽器。第一次通知時在目前使用者的登錄檔登記顯示名稱與 `autolit:` 連結，`autolit schedule off` 會移除。

**自動備份**：每日或每週流程完成後，用 SQLite 線上備份到 `data/backup/auto/`，確認能開啟且內容完整後才換成正式檔名。保留每日 7 份、每週 4 份、升級資料表前 3 份、還原前 3 份，只清理這個資料夾裡符合命名規則的檔案；`data/backup/` 的手動備份不動。升級前備份失敗就不升級。備份只含資料庫，不含 PDF 與個人設定，而且在同一顆硬碟上，無法防止硬碟損壞。

**研究提案**：`proposals.body` 是 JSON：

- `basis`：`feedback`（使用者標記為值得讀的論文）、`expert`（AI 專家認為值得讀的論文）或 `recommendations`（判斷太少，改用推薦過的論文，介面要說明）。
- `gap`、`hypothesis`、`counter_evidence`、`experiment`、`resources`、`risks`：文字。
- `support`：`[{paper_id, title, quote, why, level, fulltext}]`，至少 3 篇，引句已核對。`level` 是 `direct` 或 `indirect`，至少一篇 `direct`；`fulltext` 表示是否讀過全文摘錄。舊提案沒有這兩個欄位。
- `status`：`partial`（已有部分解法）或 `not_found`（本次檢索範圍內未找到直接解法）。
- `prior`：`[{title, url, difference, fulltext}]`，`url` 可能是 `null`。
- `search`：`{date, queries, found, scope}`。
- `recheck`：重新查核過才有，`{date, result, note, compared}`。`result` 是 `revised`（已改寫，舊版在 `proposal_revisions`）或 `unsound`（重查後認為不成立，內容不動，`note` 是原因，介面要醒目提示）；`compared` 是比較過的論文標題。`note` 在 `revised` 時可以是改寫的說明。

**研究方向追蹤**：每日流程的 `follow_up` 步驟，把使用者採用或保留的提案與資料庫比對。先用向量取整個資料庫中最接近的 1%，扣除依據論文、提案時已比較過和判定過的，一次最多 16 組，由主分析模型在一次呼叫內判定（2026-12-29 起，之前是複查模型），引句要能在摘要中找到。沒有新的相近論文就不呼叫模型。2026-12-28 實測 16 組用掉 Gemini 每週額度約 1%，已知相近的 arXiv 2611.05720 判為部分重疊，其他 15 組是只是相關。

`uv run autolit recheck <編號>` 用現行查核流程重查一個提案，會一併比較追蹤到的重疊論文，不改變使用者的決定。追蹤到 `solves` 時，每日流程會自動重查那個提案：每週最多一次，失敗後隔 3 天再試，同一篇不重複觸發，ChatGPT 額度低於 30% 時不做。

### 各模組驗收

- **M0**：空白資料夾可執行 `uv sync`、`uv run autolit init`、`uv run pytest`；同一篇預印本和會議版寫入兩次只留一筆，且狀態由 `preprint` 升為 `published`。
- **M1**：實際抓到最近 7 天 arXiv 論文和一屆 ACL、一屆 paperlists 會議；重跑不增加重複；被拒絕的投稿不標為已發表。
- **M2**：用真實資料產出 10 篇，每篇都有理由和可核對的引句；中斷後可續跑且不重複呼叫模型；離題論文不進前 10。
- **M3**：兩個 CLI 各完成一次真實的結構化輸出；逾時、額度用完、JSON 不合格都轉成明確錯誤；環境中的 API 金鑰不傳給 Codex。
- **M4**：在瀏覽器看得到 10 篇推薦，標記後重新整理仍存在；只監聽 `127.0.0.1`；Zotero 可用時一鍵存入，不可用時改提供 RIS。
- **M5**：用真實標記跑完一次「抓取、推薦、回饋、更新、再推薦」；標記不足時明確顯示證據不足，不切換版本。

## 7. 里程碑

| 里程碑 | 完成條件 | 狀態 |
|---|---|---|
| A 規劃 | 本文件、CLAUDE.md、.gitignore 已推送 | 完成 |
| B 共用部分 | M0 通過驗收 | 完成 |
| C 第一份推薦 | 使用者能在網頁看到 10 篇依摘要推薦的論文 | 完成 |
| D 校準 | 50 篇標記頁可用；標記後盲測 Codex 與 Antigravity | AI 專家完成，使用者可自行改標 |
| E 深讀與 Zotero | 深讀推薦、複查、存入 Zotero | 完成（Zotero 以隔離的空白文獻庫驗證） |
| F 迭代 | 跑完一次完整循環，產出研究提案 | 以 AI 專家的判斷跑完，維持第 1 版；每天自動累積判斷 |
| G 交付 | 全部測試通過、使用說明、憑證檢查 | 完成，每日排程已開啟 |

里程碑 C 需要 M1、M2、M3 和 M4 的最小版本，因此各模組先做到 C，再補完整功能。

## 8. 尚未確認

- 兩個訂閱的每週額度沒有公布固定數字。程式會在每次呼叫前讀取剩餘比例，到停止線或讀不到時就停止。停止線平常是剩 10%；Gemini 每週額度依使用者 2027-01-01 的要求可用到 0%（呼叫時已關閉扣點數），5 小時額度仍是 10%。審核舊論文、舊論文精選等大量工作先留下重置前每天每日流程的份（每天約每週額度 1.5%；5 小時額度在下次流程前不會重置時留 25%）。ChatGPT 依使用者 2026-12-29 的要求可用到 0%，但只在官方明確回報帳號沒有付費點數（`hasCredits` 為 false、餘額是 0）時，否則仍是 10%。呼叫途中用完時，已完成的都有存檔，論文不計失敗，恢復後自動接續；深讀與存量篇數依實際用量調整。新論文的摘要評估不受 20% 保留線限制，只受停止線限制。
- 讀取 Codex 額度使用官方標示為實驗性的介面，未來可能改變。讀不到時停止執行，避免額度用完後扣用付費點數。
- Codex 只接受 ChatGPT 訂閱登入；Antigravity 每次呼叫都關閉 AI 點數（`useG1Credits`）；環境變數中的金鑰不會傳給兩者。
- 60、20、12 這些數量是起始值，要依回饋與額度調整。5 小時額度不足時可降低 `funnel.abstract_keep`。
- Docling 與其他 PDF 工具尚未在 Windows 上實測。
- 透過 Zotero 10 的本機寫入功能存檔，尚未實測。

## 調研報告

- [免費論文來源與工具調研](https://claude.ai/artifact/MEDzxPsaAnooe15RjKg1zE)（私人連結）
- [論文推薦與迭代機制調研](https://claude.ai/artifact/EhQCmgjhrDErPtMwY84QPm)（私人連結）
