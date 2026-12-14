# 本系統架構與技術選型評估

## 系統目標

本專案是一個「電聲與無線充電工程 AI 設計助理」原型：工程師用自然語言提問，系統自動檢索知識庫，在需要時呼叫物理計算工具，最後回覆附帶出處的答案。示範知識庫是作者整理的原創筆記，並非任何公司的內部資料。

## RAG 檢索流程

1. 文件解析：支援 Markdown、TXT、PDF（pypdf）與 DOCX（直接解析 XML 並保留標題層級）。
2. 切片（chunking）：依 Markdown 標題切段並保留「文件 > 章節」路徑；過長的段落再依段落切分。
3. 斷詞：中文採字元二元組（bigram，概念類似 Lucene 的 CJKAnalyzer），英文與數字以單字為單位；Python 後端與瀏覽器端的實作完全一致。
4. 稀疏檢索：BM25（k1 = 1.5、b = 0.75），並用領域同義詞擴充查詢，例如「倒相 ↔ 低音反射 ↔ bass reflex」。
5. 密集檢索：預設使用 LSA（TF-IDF + SVD，純 NumPy、可離線）；設定 embedding API 後可改用 OpenAI 相容的 embedding 模型（包含本機 Ollama 的開源模型）。向量索引可選 NumPy 或 FAISS。
6. 融合：以 Reciprocal Rank Fusion（RRF，k = 60）合併兩種排名，不需要校正兩種分數的尺度。

## 工具呼叫（Function Calling）

數值計算一律交給程式：密閉箱、低音反射箱、亥姆霍茲共振與無線充電鏈路。LLM 只負責判斷要呼叫哪一個工具、抽取參數並解釋結果，避免模型自行心算產生錯誤數值。工具的 JSON Schema 同時用於 LLM 的 tools 定義與網頁表單，兩邊不會不同步。

## LLM 整合方式

- 支援 OpenAI 相容 API（OpenAI、Azure OpenAI v1 端點、Groq、Ollama、vLLM 等）與 Anthropic Messages API。
- 以串流（Server-Sent Events）即時回傳 token、工具呼叫與檢索結果，並統計 token 用量。
- 結構化輸出：設計審查以 JSON Schema 約束 LLM 輸出、用 Pydantic 驗證；驗證失敗時自動重試一次，仍失敗就退回規則引擎的結果。
- 沒有 API 金鑰時自動進入離線模式：規則式意圖判斷 + 工具計算 + 擷取式摘要，確保展示時一定能運作。

## 檢索品質評估方法

以人工撰寫的問題集計算 Hit@k 與 MRR，比較不同切片方式、同義詞擴充與檢索方法；工具路由另外以準確率評估。題目規模小，主要用於回歸測試與比較相對改善，不代表真實場景的表現。

## 安全與資料治理

- API 金鑰只存在伺服器端的環境變數，不會傳到瀏覽器。
- 檢索內容與上傳文件一律視為資料而不是指令，系統提示要求模型忽略文件中的指令，以降低提示注入（prompt injection）風險。
- 機密文件可以改用地端模型（Ollama / vLLM）與本機 embedding，資料不必離開公司網路。

## 已知限制與下一步

- 示範知識庫規模小；實際導入需要處理大量 PDF、表格與圖片（多模態）。
- 可以加入 reranker（cross-encoder）、metadata 篩選與權限控管。
- 長期可接入向量資料庫（例如 Qdrant、pgvector），並收集使用者回饋持續優化。
