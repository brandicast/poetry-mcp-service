r"""Interactive console client for searching poems by keyword, author, or title.

Usage:
    # 1) 自動啟動臨時 MCP Server 並進入互動搜尋模式：
    .\.venv\Scripts\python.exe test\interactive_find.py --auto-start

    # 2) 連線至已在背景或 Docker 執行的 MCP Server：
    .\.venv\Scripts\python.exe test\interactive_find.py --url http://127.0.0.1:8090

    # 3) 單次指令直接依作者／詩名／關鍵字查詢：
    .\.venv\Scripts\python.exe test\interactive_find.py --auto-start --author "李白" --title "静夜思"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = PROJECT_ROOT / "src" / "mcp_server.py"
VALID_SCOPES = ("all", "poetry", "classics")

_FIELD_PATTERN = re.compile(
    r"(作者|詩名|诗名|標題|标题|關鍵字|关键字|朝代|分類|分类)[:：](\S+)"
)

HELP_TEXT = """
指令說明（預設直接輸入文字即以「關鍵字」搜尋正文／標題／標籤／翻譯）：
  <任意文字>            依關鍵字搜尋（簡繁皆可，如：明月幾時有、西湖）
  /author <姓名>        依作者搜尋（如：/author 蘇軾）
  /title <詩名>         依詩詞名部分比對（如：/title 水調歌頭）
  /kw <關鍵字>          依關鍵字搜尋（如：/kw 但願人長久）
  組合查詢範例：         作者:李白 詩名:靜夜思   或   作者:蘇軾 關鍵字:明月
  /next / /prev         上一頁／下一頁（沿用上次查詢條件分頁）
  /id <poem_id>         依 ID 查看完整正文、標籤與白話翻譯
  /limit <數字>         設定每頁筆數（預設 10）
  /scope <範圍>         設定範圍：all（預設）、poetry 或 classics
  /help                 顯示此說明
  quit / exit           離開程式
""".strip()


@dataclass
class FindOptions:
    """Mutable search defaults for the interactive find_poems REPL."""

    scope: str = "all"
    limit: int = 10
    max_chars: int | None = None


def _configure_stdio() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _normalize_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if cleaned.endswith("/mcp"):
        cleaned = cleaned[:-4]
    return cleaned


def _check_health(base_url: str, timeout: float) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/health 回傳 HTTP {resp.status}")
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("status") != "ok":
        raise RuntimeError(f"/health 狀態異常：{data}")
    return data


def _wait_for_health(
    proc: subprocess.Popen[bytes],
    base_url: str,
    timeout: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr_text = ""
            if proc.stderr is not None:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"MCP Server 提前結束 (code={proc.returncode})：\n{stderr_text}"
            )
        try:
            return _check_health(base_url, timeout=2.0)
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"等待 {base_url}/health 超時（{timeout}s）")


def _extract_payload(result: Any) -> dict[str, Any]:
    if getattr(result, "is_error", False) or getattr(result, "isError", False):
        texts = [b.text for b in result.content if getattr(b, "text", None)]
        raise RuntimeError(" ".join(texts) or "MCP 工具回傳錯誤")
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    texts = [b.text for b in result.content if getattr(b, "text", None)]
    return json.loads("\n".join(texts))


def _preview_lines(content: str, max_lines: int = 2) -> str:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    joined = " / ".join(lines[:max_lines])
    if len(lines) > max_lines:
        joined += " ..."
    return joined


def _print_poem_full(poem: dict[str, Any], index: int | None = None) -> None:
    prefix = f"{index}. " if index is not None else ""
    print(
        f"\n{prefix}《{poem.get('title', '無題')}》— {poem.get('author', '未知')} "
        f"（{poem.get('dynasty', '未知')} / {poem.get('category', '未知')} | "
        f"id={poem.get('id', '')}）"
    )
    print(f"   正文：\n{poem.get('content', '')}")
    if poem.get("tags"):
        print(f"   標籤：{poem['tags']}")
    if poem.get("translation"):
        print(f"   白話：{poem['translation']}")


def _print_find_results(
    payload: dict[str, Any],
    query_args: dict[str, Any],
    elapsed_ms: float,
) -> None:
    filter_summary = ", ".join(
        f"{k}={v}"
        for k, v in query_args.items()
        if k in {"keyword", "title", "author", "dynasty", "category", "scope"} and v
    )
    print(
        f"\n查詢耗時：{elapsed_ms:.1f} ms | 條件：[{filter_summary}] "
        f"| offset={payload.get('offset', 0)}, count={payload.get('count', 0)}"
    )
    results = payload.get("results", [])
    if not results:
        print("找不到符合條件的詩詞。")
        return

    show_full = len(results) <= 3
    for idx, item in enumerate(results, start=1):
        if show_full:
            _print_poem_full(item, index=idx)
        else:
            print(
                f"  {idx}. 《{item.get('title', '無題')}》— {item.get('author', '未知')} "
                f"（{item.get('dynasty', '未知')} / {item.get('category', '未知')} | "
                f"id={item.get('id', '')}）"
            )
            print(f"     {_preview_lines(item.get('content', ''))}")
    if not show_full:
        print("\n提示：輸入 `/id <poem_id>` 可查看完整全文，或輸入 `/next` 看下一頁。")


def _parse_search_line(line: str, options: FindOptions) -> dict[str, Any]:
    """Parse either slash-prefixed, multi-field `key:val`, or plain keyword input."""
    args: dict[str, Any] = {
        "scope": options.scope,
        "limit": options.limit,
        "offset": 0,
    }
    if options.max_chars is not None:
        args["max_chars"] = options.max_chars

    if line.startswith("/author "):
        args["author"] = line[len("/author ") :].strip()
        return args
    if line.startswith("/title "):
        args["title"] = line[len("/title ") :].strip()
        return args
    if line.startswith("/kw "):
        args["keyword"] = line[len("/kw ") :].strip()
        return args

    matches = _FIELD_PATTERN.findall(line)
    if matches:
        key_map = {
            "作者": "author",
            "詩名": "title",
            "诗名": "title",
            "標題": "title",
            "标题": "title",
            "關鍵字": "keyword",
            "关键字": "keyword",
            "朝代": "dynasty",
            "分類": "category",
            "分类": "category",
        }
        for raw_key, raw_val in matches:
            args[key_map[raw_key]] = raw_val.strip()
        return args

    args["keyword"] = line
    return args


async def _execute_find(
    session: ClientSession,
    find_args: dict[str, Any],
) -> None:
    t0 = time.perf_counter()
    res = await session.call_tool("find_poems", find_args)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _print_find_results(_extract_payload(res), find_args, elapsed_ms)


async def _run_session(
    mcp_url: str,
    options: FindOptions,
    single_args: dict[str, Any] | None,
) -> None:
    async with streamable_http_client(mcp_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            if single_args is not None:
                await _execute_find(session, single_args)
                return

            print(f"\n已連線至 {mcp_url}")
            print(
                f"目前設定：scope={options.scope}, limit={options.limit}, "
                f"max_chars={options.max_chars}"
            )
            print(
                "輸入關鍵字、/author <姓名>、/title <詩名> 或組合（如 `作者:李白 詩名:靜夜思`）"
                "（輸入 /help 看說明，quit 離開）："
            )

            last_find_args: dict[str, Any] | None = None

            while True:
                try:
                    raw = await asyncio.to_thread(input, "\n搜尋> ")
                except (EOFError, KeyboardInterrupt):
                    print("\n已離開。")
                    break

                line = raw.strip()
                if not line:
                    continue
                lower = line.lower()
                if lower in {"quit", "exit", "/quit", "/exit"}:
                    print("已離開。")
                    break
                if lower == "/help":
                    print(HELP_TEXT)
                    continue

                if lower.startswith("/limit"):
                    arg = line[len("/limit") :].strip()
                    try:
                        val = int(arg)
                        if val < 1:
                            raise ValueError
                        options.limit = val
                        print(f"limit -> {options.limit}")
                    except ValueError:
                        print("請提供大於 0 的整數，例如：/limit 10")
                    continue

                if lower.startswith("/scope"):
                    arg = line[len("/scope") :].strip().lower()
                    if arg not in VALID_SCOPES:
                        print(f"無效的 scope：{arg}（僅支援：{', '.join(VALID_SCOPES)}）")
                    else:
                        options.scope = arg
                        print(f"scope -> {options.scope}")
                    continue

                if lower.startswith("/id "):
                    poem_id = line[len("/id ") :].strip()
                    try:
                        t0 = time.perf_counter()
                        res = await session.call_tool(
                            "get_poem_by_id", {"poem_id": poem_id}
                        )
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        data = _extract_payload(res)
                        if data.get("found"):
                            print(f"\n查詢耗時：{elapsed_ms:.1f} ms")
                            _print_poem_full(data["poem"])
                        else:
                            print(data.get("error", "找不到該作品。"))
                    except Exception as exc:
                        print(f"查詢錯誤：{exc}", file=sys.stderr)
                    continue

                if lower in {"/next", "/prev"}:
                    if last_find_args is None:
                        print("尚無前一次查詢可供分頁。")
                        continue
                    current_offset = int(last_find_args.get("offset", 0))
                    step = int(last_find_args.get("limit", options.limit))
                    if lower == "/next":
                        last_find_args["offset"] = current_offset + step
                    else:
                        last_find_args["offset"] = max(0, current_offset - step)
                    try:
                        await _execute_find(session, last_find_args)
                    except Exception as exc:
                        print(f"查詢錯誤：{exc}", file=sys.stderr)
                    continue

                if line in {"/author", "/title", "/kw", "/id"}:
                    print(f"請在 {line} 後面加上查詢內容，輸入 /help 查看範例。")
                    continue

                if line.startswith("/") and not any(
                    line.startswith(prefix)
                    for prefix in ("/author ", "/title ", "/kw ")
                ):
                    print(f"未知指令：{line}，輸入 /help 查看可用指令。")
                    continue

                find_args = _parse_search_line(line, options)
                last_find_args = dict(find_args)
                try:
                    await _execute_find(session, find_args)
                except Exception as exc:
                    print(f"查詢錯誤：{exc}", file=sys.stderr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="互動式控制台工具：依關鍵字、作者或詩詞名呼叫 find_poems MCP Tool"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8090",
        help="MCP Server 基底網址（預設 http://127.0.0.1:8090）",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="自動啟動本地 src/mcp_server.py 並在結束時關閉",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="--auto-start 使用的臨時埠號（預設 0 表示自動挑選空閒埠）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="等待伺服器啟動逾時秒數（預設 15）",
    )
    parser.add_argument("--keyword", help="單次查詢：關鍵字（詩句／標題／標籤／翻譯）")
    parser.add_argument("--author", help="單次查詢：作者姓名")
    parser.add_argument("--title", help="單次查詢：詩詞標題關鍵字")
    parser.add_argument("--dynasty", help="單次查詢：朝代")
    parser.add_argument("--category", help="單次查詢：分類")
    parser.add_argument(
        "--scope",
        choices=VALID_SCOPES,
        default="all",
        help="檢索範圍（預設 all）",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=0,
        help="正文字數上限（預設 0 表示不限字數）",
    )
    parser.add_argument("--limit", type=int, default=10, help="回傳筆數（預設 10）")
    parser.add_argument("--offset", type=int, default=0, help="分頁起始位移（預設 0）")
    return parser.parse_args(argv)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = _parse_args(argv)

    max_chars = None if args.max_chars == 0 else args.max_chars
    options = FindOptions(scope=args.scope, limit=args.limit, max_chars=max_chars)

    single_args: dict[str, Any] | None = None
    if any(
        val and val.strip()
        for val in (args.keyword, args.author, args.title, args.dynasty, args.category)
    ):
        single_args = {
            "scope": args.scope,
            "limit": args.limit,
            "offset": args.offset,
        }
        if max_chars is not None:
            single_args["max_chars"] = max_chars
        if args.keyword:
            single_args["keyword"] = args.keyword
        if args.author:
            single_args["author"] = args.author
        if args.title:
            single_args["title"] = args.title
        if args.dynasty:
            single_args["dynasty"] = args.dynasty
        if args.category:
            single_args["category"] = args.category

    proc: subprocess.Popen[bytes] | None = None
    if args.auto_start:
        port = args.port or _pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        print(f"自動啟動臨時 MCP Server ({base_url}) ...")
        proc = subprocess.Popen(
            [
                sys.executable,
                str(SERVER_SCRIPT),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    else:
        base_url = _normalize_base_url(args.url)

    try:
        if proc is not None:
            health = _wait_for_health(proc, base_url, timeout=args.timeout)
        else:
            health = _check_health(base_url, timeout=args.timeout)
        print(f"伺服器健康狀態：OK（共 {health.get('total_poems', '?')} 首）")

        asyncio.run(
            _run_session(
                mcp_url=f"{base_url}/mcp",
                options=options,
                single_args=single_args,
            )
        )
        return 0
    except Exception as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    finally:
        if proc is not None:
            _stop_process_tree(proc)


if __name__ == "__main__":
    raise SystemExit(main())
