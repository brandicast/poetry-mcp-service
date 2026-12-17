# 中文詩詞本地唯讀 MCP 服務（Poetry MCP Service）

這是一個**純本地、唯讀、零外部 API 依賴**的中文古詩詞與經典語意檢索 MCP Server，專為低記憶體主機（例如 1.9 GiB RAM 的區域網路 VM）與 AI Agent 配詩場景設計。

## 核心架構

- **零雲端 API 依賴**：查詢端完全不呼叫 Gemini API 或 Ollama，僅以 `onnxruntime` 在本機 CPU 執行 23 MB 的 `Xenova/bge-small-zh-v1.5` INT8 模型。
- **極輕量儲存與記憶體**：91,189 筆正體中文詩詞與經典（含預先生成的 AI 主題標籤與白話翻譯）儲存於唯讀 SQLite（含 FTS5 `trigram` 索引）與 per-row INT8 量化向量檔（`mmap` 按需讀取），總資料約 **277 MB**，常駐 RSS 僅 **~161 MB**（峰值 ~207 MB）。
- **混合檢索與自動簡轉繁**：支援語意意境配詩（`recommend_poetry`）、作者／詩詞名／字面關鍵字與飛花令檢索（`find_poems`）、單篇全文讀取（`get_poem_by_id`）及分類統計（`get_corpus_info`）。

## 專案結構

```text
my_poetry/
├── src/                        # MCP Server 核心程式碼（唯讀執行期）
│   ├── embedder.py             # ONNX bge-small-zh-v1.5 INT8 編碼器與量化工具
│   ├── lite_store.py           # 唯讀 SQLite (FTS5) + mmap INT8 向量檢索引擎
│   ├── poetry_service.py       # 領域服務層（scope 分流、配詩組合與去重）
│   ├── mcp_config.py           # 環境變數設定解析與驗證
│   └── mcp_server.py           # MCP Server 入口（Streamable HTTP + stdio + /health）
├── test/                       # 單元測試與整合／互動控制台工具
│   ├── test_lite.py            # 向量量化與 SQLite/FTS5 單元測試
│   ├── test_mcp_service.py     # Config、PoetryService 與 MCP Tool 註冊測試
│   ├── test_mcp_api.py         # 完整 HTTP + MCP API 端到端冒煙測試
│   ├── interactive_recommend.py# 互動式提示詞測試 recommend_poetry
│   └── interactive_find.py     # 互動式關鍵字／作者／詩詞名搜尋測試
├── docs/
│   └── gemini-agent-mcp-integration.md  # Gemini Agent 串接與 MCP Client 實作指南
├── database/.gitkeep           # 執行期掛載 database/poetry_lite/ 的佔位目錄
├── Dockerfile                  # 精簡 Python 3.12-slim 容器映像檔
├── docker-compose.yml          # mem_limit: 320m 與唯讀 volume 掛載設定
└── requirements.txt            # MCP Server 最小執行期依賴
```

*(註：原始資料集 `resource/`、ChromaDB 母庫 `database/chroma_data/`、離線建庫與測試工具 `offline_tools/`、模型檔 `models/` 及打包產物 `dist/` 均已列於 `.gitignore`，不進 Git 版控。)*

## 快速開始（本機開發與測試）

### 1. 安裝依賴與執行測試
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 單元測試
.\.venv\Scripts\python.exe -m unittest discover -s test -p "test_*.py" -v

# 端到端 API 測試（自動啟動臨時 Server 並驗證所有端點）
.\.venv\Scripts\python.exe test\test_mcp_api.py --auto-start
```

### 2. 互動式控制台測試
```powershell
# 輸入意境提示詞測試配詩（recommend_poetry）
.\.venv\Scripts\python.exe test\interactive_recommend.py --auto-start

# 依關鍵字、作者或詩詞名搜尋（find_poems）
.\.venv\Scripts\python.exe test\interactive_find.py --auto-start
```

### 3. 手動啟動 MCP Server
```powershell
# Streamable HTTP 模式（預設 http://127.0.0.1:7001/mcp，含 GET /health）
.\.venv\Scripts\python.exe src\mcp_server.py

# stdio 模式（供本機 CLI Agent 直接掛載）
.\.venv\Scripts\python.exe src\mcp_server.py --transport stdio
```

## VM Docker 部署

1. 於目標主機 clone 本程式碼倉庫後，將已打包的資料庫與模型壓縮檔解壓至對應目錄：
   ```bash
   tar -xzf poetry_lite-v1.0.0.tar.gz -C database/
   mkdir -p models
   tar -xzf bge-small-zh-v1.5-int8.tar.gz -C models/
   ```
2. 依 [docker-compose.yml](docker-compose.yml) 註解說明接入目標 Agent 的共用 Docker 網路，並使用 `docker-compose`（v1）建置與啟動容器（預設對區網公開 `7001` 埠且不對外網開放，多網卡主機可設定 `MCP_BIND_IP=192.168.68.57`，並已設定 `build.network: host` 以確保 VM 建置穩定）：
   ```bash
   docker-compose build
   docker-compose up -d
   curl http://127.0.0.1:7001/health
   ```
3. AI Agent（如 `gemini_agent`）的 MCP Client 實作與配詩呼叫策略，請參閱 **[docs/gemini-agent-mcp-integration.md](docs/gemini-agent-mcp-integration.md)**。

## 目前收錄規模與後續規劃（To-Do）

- **目前上線版本（階段 A，共 91,189 筆）**：涵蓋全唐詩（`poet.tang` 57,636）、全宋詞（`ci.song` 21,008）、元曲（10,904）、五代花間集與南唐詞（543）、詩經（305）、納蘭性德（258）、幽夢影（219）、水墨唐詩（176）、楚辭（65）、曹操詩集（26），以及論語、四書、蒙學經典（268）。
- **To-Do（階段 B — 名家宋詩精選補庫）**：
  - 全宋詩共約 25.4 萬首，若全數匯入將使資料膨脹近 4 倍並稀釋名篇排序，故現階段維持階段 A 先上線。
  - 後續可從 `resource/chinese-poetry/全唐诗/poet.song.*.json` 篩選宋代名家（如蘇軾、陸游、楊萬里、范成大、王安石、歐陽修、黃庭堅、林逋、朱熹等，約 1～2 萬首）補入離線母庫並重新打包 `poetry_lite/`。
  - [src/poetry_service.py](src/poetry_service.py) 已預留 `"poet.song"` 分類於 `POETRY_CATEGORIES`，屆時僅需替換 VM 上的唯讀資料檔並重啟容器即可完成擴充，無須修改程式碼。
