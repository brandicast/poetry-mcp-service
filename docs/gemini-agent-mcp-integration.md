# Gemini Agent（`My_LLM_Agent`）串接中文詩詞 MCP Server 開發指南

本文件提供給開發／維護 Gemini Agent（`gemini_agent` / `My_LLM_Agent`）的工程師或 AI Agent 使用，說明如何實作 MCP Client、呼叫 `poetry_mcp` 提供的唯讀詩詞檢索工具，以及「對話情境／照片意境配詩」的最佳 Prompt 與 Rerank 策略。

---

## 1. 服務總覽與連線設定

`poetry_mcp` 是一個**純本地、唯讀、零外部 API 依賴**的 MCP Server：
- 內部使用 SQLite (FTS5) + INT8 量化向量（91,189 筆正體中文詩詞與經典）與本地 ONNX `bge-small-zh-v1.5`。
- **不呼叫 Gemini API、不呼叫 Ollama、不消耗外部配額**。

| 項目 | 設定值 | 說明 |
|---|---|---|
| **MCP Transport** | **Streamable HTTP** | 官方 `mcp` SDK 2.x（相容 2025-03-26 / 2025-06-18 MCP 協定） |
| **Docker 內網端點** | `http://poetry_mcp:7001/mcp` | `gemini_agent` 與 `poetry_mcp` 位於同一個 Docker 網路時使用 |
| **區網端點** | `http://192.168.68.57:7001/mcp` | 僅限區網存取，不對外網公開；多網卡主機可透過 `MCP_BIND_IP=192.168.68.57` 鎖定區網網卡 |
| **本機測試端點** | `http://127.0.0.1:7001/mcp` | 本機開發測試時使用 |
| **健康檢查端點** | `GET /health` | 回傳 `{"status": "ok", "total_poems": 91189, ...}` |
| **讀寫權限** | 純唯讀（Read-Only） | 所有 Tools 皆標記 `readOnlyHint=True` |
| **文字編碼** | 強制正體中文（`s2twp`） | 查詢參數傳簡體字會自動轉正體比對，回傳一律為正體中文 |

---

## 2. MCP Tools 完整介面規格

目前共提供 **4 個唯讀工具**：

### 2.1 `recommend_poetry`（主力：情境／照片意境配詩）
根據提煉後的畫面意境或情緒情境，進行語意向量搜尋，並依 `(author, title)` 自動去重後回傳候選詩詞。

| 參數 | 型別 | 預設值 | 說明 |
|---|---|---|---|
| `scene_description` | `string` | **必填** | **濃縮後的 1～2 句情境或畫面意境描述**（含時間、天氣、景物、氛圍情緒）。切勿直接貼上整段對話紀錄。 |
| `mood` | `string \| null` | `null` | 情緒關鍵詞，如 `"孤寂平靜"`、`"歡快開闊"`、`"懷舊思鄉"`。 |
| `imagery` | `string \| null` | `null` | 關鍵自然或生活意象，如 `"秋雨、路燈、積水"`、`"雲海、日出、山巔"`。 |
| `scope` | `string` | `"poetry"` | `"poetry"`（預設，僅古詩詞曲，排除散文經典）、`"classics"`（論語／孟子／幽夢影／蒙學）、`"all"`（全部）。 |
| `author` | `string \| null` | `null` | 依作者精確篩選（簡繁皆可，如 `"李白"`、`"苏轼"`）。 |
| `dynasty` | `string \| null` | `null` | 依朝代篩選：`"唐"`、`"宋"`、`"元"`、`"五代"`、`"清"`、`"漢"`、`"先秦"`。 |
| `category` | `string \| null` | `null` | 依分類篩選（指定時會覆蓋 `scope`）；合法值可呼叫 `get_corpus_info` 確認。 |
| `max_chars` | `int \| null` | `200` | 正文最大字數上限（預設 `200` 過濾超長古風／散文；設為 `null` 不限字數）。 |
| `top_k` | `int` | `8` | 回傳候選筆數（建議 `6`～`8` 供 Gemini 做最後 Rerank；上限 `20`）。 |

**回傳格式範例**：
```json
{
  "query_used": "傍晚下過小雨的安靜老巷，路燈倒映在積水上，微涼但內心平靜；情緒：孤寂平靜；意象：細雨、暮色、孤燈",
  "scope": "poetry",
  "count": 8,
  "results": [
    {
      "id": "e10adc3949ba59abbe56e057f20f883e",
      "title": "生查子 一",
      "author": "孫光憲",
      "dynasty": "唐",
      "category": "poet.tang",
      "content": "寂寞掩朱門，正是天將暮。\n暗澹小庭中，滴滴梧桐雨。",
      "tags": "寂寞、黃昏、梧桐雨",
      "translation": "寂寞地關上朱紅色的門，正是黃昏時分，幽暗的小庭院裡傳來點點滴滴落在梧桐葉上的雨聲。",
      "char_count": 24,
      "score": 0.6425
    }
  ]
}
```

---

### 2.2 `find_poems`（精準條件／字面關鍵字／飛花令檢索）
不經過向量模型，直接使用 SQLite 條件過濾與 FTS5 `trigram`（3 字以上）或 `LIKE`（1～2 字）進行字面查找。

| 參數 | 型別 | 預設值 | 說明 |
|---|---|---|---|
| `keyword` | `string \| null` | `null` | 詩名、詩句、標籤或翻譯中的關鍵字（簡繁皆可，如 `"明月几时有"`、`"西湖"`、`"梅"`）。 |
| `title` | `string \| null` | `null` | 詩詞標題關鍵字（支援部分比對與簡繁自動轉換，如 `"靜夜思"`、`"水调歌头"`）。 |
| `author` | `string \| null` | `null` | 作者姓名（簡繁皆可）。 |
| `dynasty` | `string \| null` | `null` | 朝代（如 `"唐"`、`"宋"`、`"元"`）。 |
| `category` | `string \| null` | `null` | 資料分類。 |
| `scope` | `string` | `"all"` | `"all"`、`"poetry"` 或 `"classics"`（當 `scope="all"` 時，以上五個篩選條件 `keyword`、`title`、`author`、`dynasty`、`category` 至少須填一項）。 |
| `max_chars` | `int \| null` | `null` | 正文最大字數上限。 |
| `limit` | `int` | `10` | 單頁筆數（上限 `30`）。 |
| `offset` | `int` | `0` | 分頁位移。 |

**回傳格式**：`{"count": 1, "limit": 10, "offset": 0, "results": [...]}`

---

### 2.3 `get_poem_by_id`（依 ID 取得完整作品）
適合用於取得長篇古詩（如《離騷》、《長恨歌》）或《論語》篇章的完整資料。

| 參數 | 型別 | 預設值 | 說明 |
|---|---|---|---|
| `poem_id` | `string` | **必填** | 由 `recommend_poetry` 或 `find_poems` 回傳的 `id`。 |

**回傳格式**：`{"found": true, "poem": {...}}` 或 `{"found": false, "error": "找不到 ID 為 ... 的作品。"}`

---

### 2.4 `get_corpus_info`（查看合法分類、朝代與統計）
無參數。回傳目前詩庫總筆數、`poetry`／`classics`／`all` 各範圍說明與筆數，以及全部合法的 `category` 與 `dynasty` 清單。
> **重要**：若不確定某個分類字串怎麼拼（例如庫內是 `"poet.tang"`、`"ci.song"`、`"納蘭性德"` 而不是 `"唐詩"`），請先呼叫此工具查詢，不要猜測分類名稱。

---

## 3. Gemini Agent 呼叫與配詩策略（Best Practices）

### 情境 A：根據短期對話上下文配詩
- **不要**把最後幾輪聊天紀錄原封不動傳給 `recommend_poetry`（口語雜訊會稀釋向量）。
- **建議流程**：
  1. **提煉意境**：由 Gemini 先從短期對話中萃取出核心情境、情緒與具象元素。
     - 對話：「剛加班到十一點才下班，外面又冷又飄雨，走在騎樓下覺得好累但又有點想家」
     - 轉換為：
       - `scene_description`: `"深夜獨自在冷雨街頭返家，身心疲憊並思念遠方家人"`
       - `mood`: `"疲憊、孤獨、思鄉"`
       - `imagery`: `"深夜、寒雨、歸途"`
       - `top_k`: `8`
  2. **Gemini 精選（Rerank）**：檢索可能會回傳「意象相符但情緒相反」的作品。由手握完整對話脈絡的 Gemini 從 6～8 首候選中選出 **1～2 首最貼切**的作品，必要時只摘錄最切題的兩句，再用自然語氣回覆使用者。

### 情境 B：照片意境配詩（Image-to-Poetry）
1. **視覺解析（Gemini 原生多模態）**：看圖後在內部思考提取 5 個維度：
   - 時段與天氣（清晨霧氣、午後豔陽、黃昏殘照、夜雨微涼）
   - 主體與景物（海面、老街巷弄、咖啡杯、櫻花樹、山巔雲海）
   - 色調與光影（暖金餘暉、冷藍暮色、粉白花海）
   - 氛圍與情緒（熱鬧歡喜、靜謐療癒、蒼涼壯闊、淡淡惆悵）
2. **呼叫 `recommend_poetry`**：將上述 1～2 句精煉意境填入 `scene_description`，並把關鍵意象與情緒填進 `imagery` 與 `mood`，維持預設 `scope="poetry"`、`max_chars=200`、`top_k=8`。
3. **結合照片挑選回覆**：對照原圖細節，選出意象與情緒完全一致的一首詩（或只擷取兩句名句）作為圖片配詩，並可附上一句簡短賞析說明為什麼這句適合這張照片。

### 情境 C：精確找詩或詩句反查
- 當使用者問「李白寫過哪些跟月亮有關的詩」、「找一下《靜夜思》或《水調歌頭》」、「『但願人長久』出自哪裡」或玩「飛花令（含『花』字）」時，改用 **`find_poems`**（例如 `author="李白", title="靜夜思"`、`author="李白", keyword="月"` 或 `keyword="但願人長久"`），準確率遠高於語意向量搜尋。

---

## 4. Python MCP Client 實作範例（`mcp >= 2.0` + `google-genai`）

### 4.1 套件需求（在 `gemini_agent` 環境安裝）
```bash
pip install "mcp>=2.0,<3.0" "google-genai>=1.0"
```

> **SDK 注意事項**：本範例針對 `mcp` 2.x（已於 `mcp==2.3.0` 實測驗證）。在 `mcp` 2.x 中，Streamable HTTP 連線函式位於 `mcp.client.streamable_http.streamable_http_client`，且其 async context manager 回傳 **2-tuple** `(read_stream, write_stream)`。

### 4.2 獨立 Adapter：`poetry_mcp_client.py`
將所有 MCP 連線、Tool Schema 轉換與失敗降級封裝在獨立 Gateway 模組中，確保即使 `poetry_mcp` 暫時重啟或無法連線，`gemini_agent` 主對話流程也不會崩潰：

```python
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from google.genai import types
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

logger = logging.getLogger(__name__)


class PoetryMcpGateway:
    """Read-only MCP client gateway for the local Chinese poetry service."""

    def __init__(
        self,
        mcp_url: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.mcp_url = (
            mcp_url
            or os.getenv("POETRY_MCP_URL", "http://poetry_mcp:7001/mcp")
        ).strip()
        self.timeout_seconds = timeout_seconds

    async def list_gemini_tools(self) -> list[types.Tool]:
        """Fetch MCP tool schemas and convert them into Gemini FunctionDeclarations."""
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with streamable_http_client(self.mcp_url) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tools_result = await session.list_tools()

            declarations: list[types.FunctionDeclaration] = []
            for tool in tools_result.tools:
                schema = getattr(tool, "input_schema", None)
                if schema is None:
                    schema = getattr(tool, "inputSchema", None)
                declarations.append(
                    types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description or "",
                        parameters_json_schema=schema,
                    )
                )
            return [types.Tool(function_declarations=declarations)]
        except Exception as exc:
            logger.warning("無法取得 poetry_mcp 工具清單 (%s): %s", self.mcp_url, exc)
            return []

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute a poetry MCP tool and return a structured JSON dict."""
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with streamable_http_client(self.mcp_url) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            name, arguments=arguments or {}
                        )

            is_error = getattr(result, "is_error", getattr(result, "isError", False))
            if is_error:
                error_texts = [
                    block.text for block in result.content if getattr(block, "text", None)
                ]
                return {"error": "\n".join(error_texts) or "MCP 工具執行失敗"}

            structured = getattr(result, "structured_content", None)
            if structured is None:
                structured = getattr(result, "structuredContent", None)
            if structured is not None:
                return structured

            text_blocks = [
                block.text for block in result.content if getattr(block, "text", None)
            ]
            joined = "\n".join(text_blocks).strip()
            if not joined:
                return {}
            try:
                parsed = json.loads(joined)
                return parsed if isinstance(parsed, dict) else {"result": parsed}
            except json.JSONDecodeError:
                return {"text": joined}
        except Exception as exc:
            logger.warning("呼叫 poetry_mcp 工具 %s 失敗: %s", name, exc)
            return {"error": f"詩詞檢索服務暫時無法使用：{exc}"}
```

> **效能提示**：單次短連線每次呼叫 `streamable_http_client` 僅多一次本地握手（區域網路約數毫秒）；若希望極致復用連線，也可改用 `contextlib.AsyncExitStack` 在應用程式啟動時維持單一長駐 `ClientSession`（斷線時自動重建），並於 shutdown 時釋放。

### 4.3 串接 `google-genai` Tool Loop 範例

```python
from __future__ import annotations

import asyncio
from google import genai
from google.genai import types

from poetry_mcp_client import PoetryMcpGateway

SYSTEM_INSTRUCTION = """
你是一位懂得賞析中文古典詩詞的助手。
當需要為使用者的對話情緒、故事或照片意境配詩時：
1. 請先將脈絡或照片畫面濃縮為 1~2 句純粹的景物、時序與情緒描述，再呼叫 recommend_poetry（建議 top_k=8）。
2. 切勿把整段聊天逐字稿直接丟進 scene_description。
3. 取得候選詩詞後，結合上下文或原圖意境挑選出最貼合的 1~2 首（或只摘最契合的名句），並說明配詩緣由。
4. 若使用者指定找某位作者、特定詩詞名、某句名言或飛花令字詞，請改用 find_poems。
""".strip()


async def chat_with_poetry_tools(
    user_prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/jpeg",
) -> str:
    client = genai.Client()  # 自動讀取 GEMINI_API_KEY
    gateway = PoetryMcpGateway()

    tools = await gateway.list_gemini_tools()
    tool_names = {
        decl.name
        for tool in tools
        for decl in (tool.function_declarations or [])
    }

    parts: list[types.Part | str] = [user_prompt]
    if image_bytes is not None:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))

    contents: list[types.Content] = [
        types.Content(role="user", parts=[
            p if isinstance(p, types.Part) else types.Part.from_text(text=p)
            for p in parts
        ])
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=tools or None,
    )

    # 最多允許 4 輪 tool-calling（例如先查 get_corpus_info，再查 recommend_poetry）
    for _ in range(4):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )
        if not response.function_calls:
            return response.text or ""

        contents.append(response.candidates[0].content)

        tool_response_parts: list[types.Part] = []
        for fn_call in response.function_calls:
            if fn_call.name in tool_names:
                tool_output = await gateway.call_tool(
                    fn_call.name, dict(fn_call.args or {})
                )
            else:
                tool_output = {"error": f"未知的工具：{fn_call.name}"}

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_call.name,
                    response=tool_output,
                )
            )
        contents.append(types.Content(role="tool", parts=tool_response_parts))

    return "抱歉，本次詩詞檢索呼叫次數超過上限，請換個說法再試一次。"


if __name__ == "__main__":
    reply = asyncio.run(
        chat_with_poetry_tools("剛加完班走進微涼的夜雨裡，看著街燈反光有點累又想家，送我一首詩吧")
    )
    print(reply)
```

> **提示**：如果你的 `google-genai` 版本有直接支援 Python SDK 原生 async MCP `ClientSession`（`tools=[session]` 自動執行工具），也可直接傳入長駐的 `ClientSession`；使用上方 `PoetryMcpGateway` 的 `FunctionDeclaration` 轉接寫法，則保證在所有支援 `parameters_json_schema` 的 `google-genai` 版本都能穩定控制逾時與異常降級。

---

## 5. VM (`192.168.68.57`) Docker 部署與串接檢查清單

1. **準備唯讀資料到 VM**（假設部署目錄為 `/home/brandicast/services/my_poetry`）：
   - 將打包好的 `poetry_lite-v1.0.0.tar.gz` 解壓到 `database/`（產生 `database/poetry_lite/`，約 277 MB：`poetry_lite.sqlite`、`vectors.int8.npy`、`scales.f32.npy`）
   - 將 `bge-small-zh-v1.5-int8.tar.gz` 解壓到 `models/`（產生 `models/bge-small-zh-v1.5/`，約 23 MB：`onnx/model_int8.onnx`、`tokenizer.json`）
   - **不需要**複製原始 ChromaDB 或 JSON 來源檔到 VM，可節省超過 1.5 GB 空間。
2. **將 `poetry_mcp` 與 `gemini_agent` 加入同一個 Docker 網路**：
   - 先在 VM 確認 `gemini_agent` 使用的網路名稱：
     ```bash
     docker inspect gemini_agent --format '{{json .NetworkSettings.Networks}}'
     ```
   - 在本專案 `docker-compose.yml` 取消 `networks` 註解，填入該網路名稱（例如 `bot_default`），並確認採用 Compose v1 格式（`version: "2.4"`、`build.network: host` 與 `mem_limit: 320m`）。
   - 服務預設將 `7001` 埠綁定對區網公開（請勿對公網開放 `7001` 埠；多網卡主機可設定 `MCP_BIND_IP=192.168.68.57` 鎖定區網網卡）。
   - 啟動服務：
     ```bash
     docker-compose build
     docker-compose up -d
     ```
3. **設定 `gemini_agent` 環境變數**：
   ```env
   POETRY_MCP_URL=http://poetry_mcp:7001/mcp
   ```
   （若為 Docker 網路以外的區網用戶端連線，請改用 `http://192.168.68.57:7001/mcp`。）
4. **上線驗證**：
   - 檢查容器健康狀態與記憶體使用量：
     ```bash
     docker ps --filter name=poetry_mcp
     docker stats --no-stream poetry_mcp
     curl http://127.0.0.1:7001/health
     curl http://192.168.68.57:7001/health
     ```
   - 從 `gemini_agent` 容器內部測試連通與 Tool 呼叫：
     ```bash
     docker exec -it gemini_agent python -c "
     import asyncio
     from mcp import ClientSession
     from mcp.client.streamable_http import streamable_http_client

     async def main():
         async with streamable_http_client('http://poetry_mcp:7001/mcp') as (r, w):
             async with ClientSession(r, w) as s:
                 await s.initialize()
                 tools = await s.list_tools()
                 print('Tools:', [t.name for t in tools.tools])
                 res = await s.call_tool('recommend_poetry', {'scene_description': '秋夜看海邊夕陽思念老朋友', 'top_k': 3})
                 print('Sample hit:', res.structured_content['results'][0]['title'])

     asyncio.run(main())
     "
     ```
