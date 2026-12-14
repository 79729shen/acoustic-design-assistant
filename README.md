# Acoustic Design Assistant｜電聲與無線充電工程 AI 設計助理

[![CI](https://github.com/79729shen/acoustic-design-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/79729shen/acoustic-design-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20streaming-009688)
![Vue](https://img.shields.io/badge/Vue%203-Chart.js-42b883)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

把**物理模型**（Thiele–Small 箱體、亥姆霍茲共振、無線充電鏈路）、**RAG 工程知識庫**與 **LLM 對話介面**整合成一站式的工程設計工具。
工程師用自然語言提問，系統自動檢索知識庫、在需要時以 **Function Calling** 呼叫計算工具，並回覆**附出處**的答案；所有數值一律由程式計算，不讓 LLM 心算。

**線上展示（免安裝，瀏覽器即可操作）：** https://79729shen.github.io/acoustic-design-assistant/
（展示版在瀏覽器內以 JavaScript 執行檢索與全部計算；LLM 功能需在本機或伺服器端設定 API 金鑰。）

![AI 設計助理：Function Calling 與出處](docs/screenshots/chat-tool-calling.png)

---

## 功能一覽

| 分頁 | 內容 |
|---|---|
| **AI 設計助理** | RAG + Function Calling 的對話介面；SSE 串流回傳 token、工具呼叫與檢索分數；回答中的 `[n]` 可點開對應的知識庫原文；顯示延遲與 token 用量 |
| **聲學計算** | 密閉箱（fc、Qtc、f3、峰值、達到目標 Qtc 的容積）、低音反射箱（Small 四階模型、導管長度、與同容積密閉箱比較）、亥姆霍茲共振（端點修正、±10% 製造公差敏感度、反推頸長） |
| **無線充電** | 串聯–串聯補償鏈路：互感、補償電容、η_max = k²Q1Q2/(1+√(1+k²Q1Q2))²、最佳負載、輸出功率、達到目標效率所需的 k |
| **量測資料分析** | 上傳 CSV：頻響 limit mask 判定、批次良率、靈敏度 Cpk、平均 ±3σ 包絡、失效頻段與可能原因；感測器/音訊訊號的 FFT、THD、THD+N、SNR、峰值因數 |
| **設計審查 DRC** | 像 IC Layout 的 DRC：規則引擎判定錯誤/警告；LLM 模式以 **JSON Schema 結構化輸出**產生審查意見並以 Pydantic 驗證 |
| **知識庫與檢索** | 上傳 PDF / DOCX / Markdown / TXT（含 Big5）即時建立索引；BM25 / Dense / Hybrid 檢索結果並排比較 |
| **檢索品質評估** | Hit@k、MRR、Section@1 的實驗紀錄與錯誤分析 |

## 技術重點

| 面向 | 實作 | 程式位置 |
|---|---|---|
| Python 後端 | FastAPI（REST + Server-Sent Events）、Pydantic 驗證、pandas / NumPy 資料處理 | `app/main.py`、`app/tools/` |
| LLM 串接 | OpenAI 相容 Chat Completions（OpenAI、Azure OpenAI v1、Groq、Ollama、vLLM）與 Anthropic Messages API；**串流**、**tool use**、token 用量統計 | `app/llm/providers.py` |
| Function Calling | 工具的 JSON Schema 同時給 LLM 與網頁表單使用；多步工具迴圈、引用編號驗證、失敗自動退回離線模式 | `app/tools/__init__.py`、`app/llm/agent.py` |
| Prompt 工程 | 工程情境 System Prompt、Few-shot 範例、提示注入防護、token 預算打包 | `app/llm/prompts.py`、`app/llm/tokens.py` |
| 結構化輸出 | OpenAI `json_schema`（strict）→ 不支援時退回 `json_object`；Anthropic 以 forced tool 取得 JSON；Pydantic 驗證失敗自動重試 | `app/llm/agent.py`（`review`） |
| RAG Pipeline | 文件解析 → 依標題切片 → BM25（中文 bigram + 領域同義詞）＋ Dense（離線 LSA 或 Embedding API）→ RRF 融合；向量索引可選 NumPy 或 **FAISS** | `app/rag/` |
| 檢索評估與調校 | 80 題問題集（dev / test / hard），比較切片、同義詞、檢索方法；CI 以門檻做回歸測試 | `eval/` |
| 前端 SPA | Vue 3 + Chart.js（對數頻率軸、limit mask、包絡）+ 原生 SVG 架構圖，無建置步驟 | `web/` |
| 地端部署 | Ollama / vLLM 透過 OpenAI 相容端點；docker compose 內附 Ollama profile | `docker-compose.yml` |
| 工程品質 | 61 個 pytest 測試（含 mock LLM 串流、JS/Python parity）、GitHub Actions、Docker | `tests/`、`.github/workflows/` |

## 快速開始

### Windows（最簡單）

1. 下載或 clone 這個 repo。
2. 雙擊 `run_windows.bat`：第一次會自動建立虛擬環境並安裝套件，接著開啟 http://localhost:8000 。
3. 沒有 API 金鑰也能用（離線模式）；要啟用 LLM，編輯自動產生的 `.env`（見下方）後重新啟動。

### macOS / Linux

```bash
./run.sh                      # 或：pip install -r requirements.txt && uvicorn app.main:app
```

### Docker

```bash
docker compose up --build                       # http://localhost:8000
docker compose --profile local-llm up --build   # 另外啟動地端 Ollama
```

### 設定 LLM（`.env`）

```ini
# OpenAI 相容（OpenAI / Azure OpenAI v1 / Groq / Ollama / vLLM）
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=<模型名稱>

# 地端 Ollama（資料不出本機）
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_MODEL=qwen2.5:7b

# Anthropic
# LLM_PROVIDER=anthropic
# LLM_API_KEY=...
# LLM_MODEL=claude-haiku-5-5
```

完整選項見 [`.env.example`](.env.example)。API 金鑰只存在伺服器端，不會傳到瀏覽器。

## 系統架構

```mermaid
flowchart LR
    UI["Web SPA<br/>Vue 3 · Chart.js"] -- "REST / SSE" --> API["FastAPI"]
    API --> AG["Agent<br/>System Prompt · Few-shot<br/>Tool loop · Token 預算 · 引用驗證"]
    AG --> LLM["LLM Providers<br/>OpenAI 相容 / Azure / Groq / Ollama<br/>Anthropic"]
    AG --> RAG["RAG 知識庫<br/>解析 → 切片 → BM25 + Dense → RRF"]
    AG --> TOOLS["工程計算工具<br/>箱體 · 亥姆霍茲 · 無線充電<br/>頻響 limit · FFT · DRC"]
    UI -. "GitHub Pages 版" .-> ENG["engine.js<br/>（與 Python 做 parity 測試）"]
```

**設計原則**

- **數值交給程式、語言交給 LLM**：LLM 只負責判斷工具、抽取參數與解釋；計算結果原樣引用並標註「工具計算」。
- **每個回答都有出處**：context 以 `[n]` 編號，回答中的引用會驗證是否存在，不存在的編號會被標出。
- **一定能展示**：沒有金鑰或 LLM 呼叫失敗時自動進入離線模式（規則式意圖判斷 + 工具計算 + 擷取式摘要）。
- **供應商中立**：一套 agent 支援 OpenAI 相容與 Anthropic 兩種協定；機密文件可改用地端模型與本機 embedding。

## 檢索品質評估

`python -m eval.run_eval`（題目：dev 30、test 20、跨語言/口語 hard 30；工具路由 30 題）

| 實驗 | 設定 | dev Hit@1 | dev Section@1 | test Hit@1 | test Section@1 | hard Hit@1 | hard MRR | hard Section@1 |
|---|---|---|---|---|---|---|---|---|
| A | 固定長度切片 + BM25 | 0.93 | — | 0.95 | — | 0.97 | 0.983 | — |
| B | 標題感知切片 + BM25 | 0.97 | 0.77 | 1.00 | 1.00 | 1.00 | 1.000 | 0.77 |
| C1 | B + 同義詞 v1（權重 0.6） | 0.97 | 0.80 | 1.00 | 0.94 | 0.93 | 0.961 | 0.82 |
| C2 | B + 同義詞 v2（權重 0.4、移除泛用詞） | 0.97 | 0.83 | 1.00 | 0.94 | 1.00 | 1.000 | 0.86 |
| D | LSA 密集檢索（TF-IDF + SVD） | 0.97 | 0.83 | 1.00 | 0.94 | 0.97 | 0.983 | 0.86 |
| E | Hybrid：C2 + D（RRF） | 0.97 | 0.83 | 1.00 | 0.94 | 1.00 | 1.000 | 0.86 |

離線工具路由：工具選擇正確率 100%、參數抽取完全正確率 100%（30 題，含單位換算如 mΩ、µH、cc、公升）。

**解讀與誠實說明**

- 知識庫小，文件層級命中率接近飽和；差異主要在**章節層級（Section@1）**與跨語言、口語查詢。
- 同義詞 v1 提升 hard 集章節精準度，但把「失真」擴充成 THD 造成誤判；v2 依錯誤分析移除泛用詞、調低權重。test 集有一題因同義詞退步——同義詞表需要持續以錯誤分析維護。
- 題目由作者撰寫、規模小；hard 集曾用於 v2 的錯誤分析，數字偏樂觀，test 集未參與調整。這些數字適合回歸測試與相對比較，不代表真實場景表現。

## 測試

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 61 passed
```

| 測試檔 | 驗證內容 |
|---|---|
| `test_tools.py` | 公式對照：B4 對齊 f3 = Fs、Qtc = 1 時峰值 +1.25 dB、亥姆霍茲與聲學集總參數等價、η_max 與最佳負載對照暴力搜尋、THD／THD+N／SNR 已知值（含非整數週期與不同雜訊量） |
| `test_rag.py` | 中文 bigram、同義詞加權、標題切片、DOCX（中文 Word 樣式 ID）/ PDF / Big5 解析、FAISS 與 NumPy 結果一致、上傳持久化、Embedding API 快取與失敗退回 |
| `test_llm.py` | 以 mock 伺服器模擬 **OpenAI 串流 tool-call delta** 與 **Anthropic input_json_delta**、多步工具迴圈、token 統計、401 退回離線、結構化輸出重試與退回 |
| `test_api.py` | 所有 API、SSE、CSV 上傳、文件上傳後可被檢索並引用 |
| `test_parity.py` | 在 Node.js 執行 `web/engine.js`，與 Python 比對斷詞、BM25 排名與分數、路由、全部計算結果 |
| `test_eval.py` | 檢索品質與路由正確率門檻（回歸測試） |

## 專案結構

```
app/
  main.py            FastAPI：REST + SSE、文件/CSV 上傳、靜態網頁
  config.py          環境變數設定（.env）
  llm/               providers（OpenAI 相容 / Anthropic）、agent、prompts、token 預算、離線模式
  rag/               文件解析、切片、BM25 / LSA / Embedding / FAISS、RRF、知識庫、lexicon.json
  tools/             聲學、無線充電、頻響 limit、訊號分析、DRC、CSV 解析、工具註冊表
knowledge/           示範知識庫（10 份原創整理筆記）
samples/             合成量測資料（頻響批次、振動、音訊）與上傳示範文件
eval/                問題集、評估腳本、結果
web/                 Vue 3 SPA、engine.js（瀏覽器版引擎）、樣式
docs/                GitHub Pages 靜態展示版（scripts/build_static.py 產生）
tests/               pytest（含 mock LLM 與 JS parity）
```

## 截圖

| | |
|---|---|
| ![RAG 出處](docs/screenshots/chat-rag-citations.png) | ![頻響良率](docs/screenshots/fr-limit-yield.png) |
| ![低音反射箱](docs/screenshots/vented-box.png) | ![無線充電](docs/screenshots/wireless-power.png) |
| ![FFT 訊號分析](docs/screenshots/signal-fft.png) | ![設計審查](docs/screenshots/design-review.png) |
| ![檢索比較](docs/screenshots/retrieval-compare.png) | ![評估](docs/screenshots/eval.png) |

## 限制與下一步

- 物理模型為小訊號集總參數模型（忽略音圈電感、非線性、導管風速等），適合設計初期估算，最終仍需模擬與量測確認。
- 示範知識庫規模小，且為原創整理筆記（非任何公司內部資料）；量測資料為固定亂數種子產生的合成資料（`scripts/make_samples.py`）。
- 實際導入可加入：reranker（cross-encoder）、metadata 篩選與權限控管、向量資料庫（Qdrant / pgvector）、表格與圖片（多模態）解析、使用者回饋迴圈。
- LLM 路徑以 mock 伺服器完整測試通訊協定；實際模型的回答品質需依所選模型另行評估。
- 訊號分析以 FFT（4 項 Blackman–Harris 窗）估計 THD、THD+N 與 SNR，非整數週期訊號的量測底限約 89 dB；SNR 在 80 dB 以內誤差小於 1 dB，更高品質的音訊量測應使用音訊分析儀或同步取樣。

## 開發說明

本專案在 AI 程式助理（Claude）協助下完成；公式出處標註於程式註解與知識庫文件，並以單元測試驗證，數值可由測試重現。

作者：沈龍翔 Long-Xiang Shen（[GitHub @79729shen](https://github.com/79729shen)）｜授權：MIT
