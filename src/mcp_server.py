"""Read-only Poetry MCP Server supporting Streamable HTTP and stdio transports."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Ensure sibling modules in src/ resolve whether run as `python src/mcp_server.py` or imported.
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

from embedder import OnnxBgeEmbedder
from lite_store import LitePoetryStore
from mcp_config import McpConfig, load_mcp_config
from poetry_service import PoetryService

logger = logging.getLogger("poetry_mcp")

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

_SERVER_INSTRUCTIONS = (
    "本服務提供純本地唯讀的中文古詩詞與經典語意檢索（共 91,189 筆，含唐詩、宋詞、元曲、"
    "詩經、楚辭、五代詞、納蘭詞及四書蒙學等，皆為正體中文）。"
    "進行對話或照片配詩時，請先將上下文或畫面意境提煉為 1~2 句純粹的景物、季節與情緒描述"
    "（不要直接傳入整段對話逐字稿），呼叫 recommend_poetry 取得 6~8 首候選後，再由你精選最貼切的作品或名句。"
    "若需要依作者、朝代或詩句關鍵字精確查找，請使用 find_poems；查詢前如不確定分類名稱，可先呼叫 get_corpus_info。"
)


def create_mcp_server(service: PoetryService, config: McpConfig) -> MCPServer:
    """Create and configure a read-only MCPServer bound to a PoetryService."""
    mcp = MCPServer(
        name="chinese-poetry",
        title="中文詩詞本地 RAG 檢索服務",
        description="純本地 SQLite + INT8 ONNX 唯讀詩詞語意與關鍵字檢索 MCP Server",
        instructions=_SERVER_INSTRUCTIONS,
        version="1.0.0",
        log_level=config.log_level,  # type: ignore[arg-type]
    )

    @mcp.custom_route("/health", methods=["GET"], name="health_check")
    async def health_check(request: Request) -> JSONResponse:
        del request
        stats = service.store.get_stats()
        return JSONResponse(
            {
                "status": "ok",
                "total_poems": stats["total_poems"],
                "embedding_model": stats["meta"].get("embedding_model", ""),
                "quantization": stats["meta"].get("quantization", ""),
            }
        )

    @mcp.tool(
        name="recommend_poetry",
        title="意境與情境配詩",
        description=(
            "根據提煉後的畫面意境或情緒情境，語意推薦最相配的古詩詞。"
            "呼叫前請先將對話脈絡或照片內容濃縮為 1~2 句景物／時間／情緒描述（切勿直接貼上整段對話紀錄），"
            "建議取 top_k=6~8 候選後再由 Agent 挑選最合適的 1~2 首或摘錄名句。"
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def recommend_poetry(
        scene_description: str,
        mood: str | None = None,
        imagery: str | None = None,
        scope: str = "poetry",
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        max_chars: int | None = 200,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Recommend poems matching a distilled scene or mood description.

        Args:
            scene_description: 濃縮後的 1~2 句情境或照片意境描述（必填，例如「傍晚細雨後安靜的巷口，路燈映在水面，微涼孤寂」）。
            mood: 情緒關鍵詞（選填，如「孤寂平靜」、「歡快開闊」、「懷舊思鄉」）。
            imagery: 畫面或自然意象（選填，如「秋雨、夕陽、古寺、飛鳥」）。
            scope: 檢索範圍；'poetry'（預設，僅古詩詞曲）、'classics'（論語／孟子／幽夢影／蒙學）、或 'all'。
            author: 依作者精確篩選（選填，簡繁皆可，如「李白」、「苏轼」）。
            dynasty: 依朝代精確篩選（選填，如「唐」、「宋」、「元」、「五代」、「清」、「漢」、「先秦」）。
            category: 依分類精確篩選（選填，如「poet.tang」、「ci.song」、「yuanqu」、「納蘭性德」）。
            max_chars: 正文最大字數上限（預設 200，適合對話與配圖；設為 null 可不限字數）。
            top_k: 回傳候選筆數（預設 8，上限依伺服器設定，預設最高 20）。
        """
        return service.recommend_poetry(
            scene_description=scene_description,
            mood=mood,
            imagery=imagery,
            scope=scope,
            author=author,
            dynasty=dynasty,
            category=category,
            max_chars=max_chars,
            top_k=top_k,
        )

    @mcp.tool(
        name="find_poems",
        title="精準條件與關鍵字查詩",
        description=(
            "依詩詞名、作者、朝代、分類或字面關鍵字精確查找詩詞（支援簡繁自動轉換與飛花令字詞檢索）。"
            "適合「找李白的詩」、「找《靜夜思》」、「包含『明月幾時有』的詞」等精確需求，不經過向量模型。"
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def find_poems(
        keyword: str | None = None,
        title: str | None = None,
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        scope: str = "all",
        max_chars: int | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Find or browse poems by exact metadata filters, title, and/or keyword.

        Args:
            keyword: 詩名、詩句、標籤或翻譯中的關鍵字（選填，簡繁皆可，如「明月几时有」、「西湖」）。
            title: 詩詞標題關鍵字（選填，支援部分比對與簡繁自動轉換，如「靜夜思」、「水调歌头」）。
            author: 作者姓名（選填，簡繁皆可）。
            dynasty: 朝代（選填，如「唐」、「宋」、「元」）。
            category: 資料分類（選填）。
            scope: 檢索範圍；'all'（預設）、'poetry' 或 'classics'。
            max_chars: 正文最大字數上限（選填）。
            limit: 回傳筆數（預設 10，最高依伺服器設定）。
            offset: 分頁起始位移（預設 0）。
        """
        return service.find_poems(
            keyword=keyword,
            title=title,
            author=author,
            dynasty=dynasty,
            category=category,
            scope=scope,
            max_chars=max_chars,
            limit=limit,
            offset=offset,
        )

    @mcp.tool(
        name="get_poem_by_id",
        title="依 ID 取得完整詩詞",
        description="根據作品 ID 取得完整原文、主題標籤、白話翻譯與中繼資料（適合查看長篇作品全文）。",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def get_poem_by_id(poem_id: str) -> dict[str, Any]:
        """Fetch a single poem record by its unique ID.

        Args:
            poem_id: 作品的唯一識別碼（由 recommend_poetry 或 find_poems 回傳的 id 欄位）。
        """
        return service.get_poem_by_id(poem_id=poem_id)

    @mcp.tool(
        name="get_corpus_info",
        title="查看詩庫統計與分類清單",
        description="取得目前詩庫的總筆數、支援的 scope、合法的 category 與 dynasty 名稱清單，以及各類統計。",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    def get_corpus_info() -> dict[str, Any]:
        """Return available scopes, valid category/dynasty filters, and corpus counts."""
        return service.get_corpus_info()

    return mcp


def build_service_from_config(config: McpConfig) -> PoetryService:
    """Instantiate Embedder, read-only LitePoetryStore, and PoetryService."""
    logger.info("Loading ONNX embedder from %s (threads=%d)", config.model_dir, config.onnx_threads)
    embedder = OnnxBgeEmbedder.from_pretrained(
        model_dir=config.model_dir,
        intra_op_num_threads=config.onnx_threads,
    )
    logger.info("Opening read-only SQLite + INT8 store at %s", config.lite_dir)
    store = LitePoetryStore(config.lite_dir)
    return PoetryService(
        store=store,
        embedder=embedder,
        max_top_k=config.max_top_k,
        max_limit=config.max_limit,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="唯讀中文詩詞 MCP Server")
    parser.add_argument("--transport", choices=("streamable-http", "stdio"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--lite-dir")
    parser.add_argument("--model-dir")
    parser.add_argument("--threads", type=int)
    return parser.parse_args(argv)


def _merge_cli_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    if args.transport:
        env["MCP_TRANSPORT"] = args.transport
    if args.host:
        env["MCP_HOST"] = args.host
    if args.port is not None:
        env["MCP_PORT"] = str(args.port)
    if args.lite_dir:
        env["POETRY_LITE_DIR"] = args.lite_dir
    if args.model_dir:
        env["POETRY_MODEL_DIR"] = args.model_dir
    if args.threads is not None:
        env["POETRY_ONNX_THREADS"] = str(args.threads)
    return env


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stderr,):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    args = _parse_args(argv)
    config = load_mcp_config(_merge_cli_env(args))
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    service = build_service_from_config(config)
    mcp = create_mcp_server(service, config)
    try:
        if config.transport == "stdio":
            logger.info("Starting Poetry MCP Server (transport=stdio)")
            mcp.run(transport="stdio")
        else:
            logger.info(
                "Starting Poetry MCP Server (transport=streamable-http, http://%s:%d/mcp)",
                config.host,
                config.port,
            )
            mcp.run(
                transport="streamable-http",
                host=config.host,
                port=config.port,
            )
        return 0
    finally:
        logger.info("Shutting down Poetry MCP Server and closing read-only store")
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
