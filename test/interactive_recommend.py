r"""Interactive console client for testing the `recommend_poetry` MCP tool.

Usage:
    # 1) 自動啟動臨時 MCP Server 並進入互動輸入模式：
    .\.venv\Scripts\python.exe test\interactive_recommend.py --auto-start

    # 2) 連線至已在背景或 Docker 執行的 MCP Server：
    .\.venv\Scripts\python.exe test\interactive_recommend.py --url http://127.0.0.1:8090

    # 3) 單次直接帶入提示詞查詢：
    .\.venv\Scripts\python.exe test\interactive_recommend.py --auto-start --prompt "傍晚下過小雨的老巷，有點孤單但很平靜" --top_k 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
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
VALID_SCOPES = ("poetry", "classics", "all")

HELP_TEXT = """
指令說明（直接輸入句子即可呼叫 recommend_poetry 配詩）：
  /mood [文字]       設定或清除情緒關鍵詞（不加文字代表清除）
  /imagery [文字]    設定或清除畫面意象（不加文字代表清除）
  /top_k <數字>      設定回傳候選筆數（預設 5）
  /scope <範圍>      設定範圍：poetry（預設）、classics 或 all
  /author [姓名]     設定或清除作者篩選（簡繁皆可）
  /dynasty [朝代]    設定或清除朝代篩選（如 唐、宋、元）
  /category [分類]   設定或清除分類篩選（如 poet.tang、ci.song）
  /max_chars <數字>  設定正文字數上限（設 0 代表不限字數）
  /status            顯示目前所有篩選參數
  /reset             重設所有篩選參數為預設值
  /help              顯示此說明
  quit / exit        離開程式
""".strip()


@dataclass
class QueryOptions:
    """Mutable query options controlled by CLI flags and REPL slash commands."""

    top_k: int = 5
    scope: str = "poetry"
    max_chars: int | None = 200
    author: str | None = None
    dynasty: str | None = None
    category: str | None = None
    mood: str | None = None
    imagery: str | None = None

    def to_arguments(self, scene_description: str) -> dict[str, Any]:
        args: dict[str, Any] = {
            "scene_description": scene_description,
            "scope": self.scope,
            "top_k": self.top_k,
            "max_chars": self.max_chars,
        }
        if self.mood:
            args["mood"] = self.mood
        if self.imagery:
            args["imagery"] = self.imagery
        if self.author:
            args["author"] = self.author
        if self.dynasty:
            args["dynasty"] = self.dynasty
        if self.category:
            args["category"] = self.category
        return args

    def summary(self) -> str:
        return (
            f"scope={self.scope}, top_k={self.top_k}, max_chars={self.max_chars}, "
            f"mood={self.mood or '無'}, imagery={self.imagery or '無'}, "
            f"author={self.author or '無'}, dynasty={self.dynasty or '無'}, "
            f"category={self.category or '無'}"
        )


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


def _print_results(payload: dict[str, Any], elapsed_ms: float) -> None:
    print(f"\n查詢耗時：{elapsed_ms:.1f} ms | 實際組合查詢：{payload.get('query_used', '')}")
    results = payload.get("results", [])
    if not results:
        print("找不到符合條件的詩詞，請試著放寬篩選條件或調整描述。")
        return

    for idx, item in enumerate(results, start=1):
        print(
            f"\n{idx}. 《{item.get('title', '無題')}》— {item.get('author', '未知')} "
            f"（{item.get('dynasty', '未知')} / {item.get('category', '未知')} | "
            f"score={item.get('score', 0.0):.4f} | id={item.get('id', '')}）"
        )
        print(f"   正文：{item.get('content', '')}")
        if item.get("tags"):
            print(f"   標籤：{item['tags']}")
        if item.get("translation"):
            print(f"   白話：{item['translation']}")


def _handle_command(
    line: str,
    options: QueryOptions,
    defaults: QueryOptions,
) -> bool:
    """Process a slash command. Returns True if caller should keep running."""
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/quit", "/exit"}:
        return False
    if cmd == "/help":
        print(HELP_TEXT)
        return True
    if cmd == "/status":
        print(f"目前設定：{options.summary()}")
        return True
    if cmd == "/reset":
        options.top_k = defaults.top_k
        options.scope = defaults.scope
        options.max_chars = defaults.max_chars
        options.author = defaults.author
        options.dynasty = defaults.dynasty
        options.category = defaults.category
        options.mood = defaults.mood
        options.imagery = defaults.imagery
        print(f"已重設為：{options.summary()}")
        return True
    if cmd == "/mood":
        options.mood = arg or None
        print(f"mood -> {options.mood or '無'}")
        return True
    if cmd == "/imagery":
        options.imagery = arg or None
        print(f"imagery -> {options.imagery or '無'}")
        return True
    if cmd == "/author":
        options.author = arg or None
        print(f"author -> {options.author or '無'}")
        return True
    if cmd == "/dynasty":
        options.dynasty = arg or None
        print(f"dynasty -> {options.dynasty or '無'}")
        return True
    if cmd == "/category":
        options.category = arg or None
        print(f"category -> {options.category or '無'}")
        return True
    if cmd == "/scope":
        val = arg.lower()
        if val not in VALID_SCOPES:
            print(f"無效的 scope：{arg}（僅支援：{', '.join(VALID_SCOPES)}）")
        else:
            options.scope = val
            print(f"scope -> {options.scope}")
        return True
    if cmd == "/top_k":
        try:
            val = int(arg)
            if val < 1:
                raise ValueError
            options.top_k = val
            print(f"top_k -> {options.top_k}")
        except ValueError:
            print("請提供大於 0 的整數，例如：/top_k 8")
        return True
    if cmd == "/max_chars":
        try:
            val = int(arg)
            if val < 0:
                raise ValueError
            options.max_chars = None if val == 0 else val
            print(f"max_chars -> {options.max_chars}")
        except ValueError:
            print("請提供 >= 0 的整數（0 代表不限字數），例如：/max_chars 200")
        return True

    print(f"未知指令：{cmd}，輸入 /help 查看可用指令。")
    return True


async def _run_session(
    mcp_url: str,
    options: QueryOptions,
    defaults: QueryOptions,
    single_prompt: str | None,
) -> None:
    async with streamable_http_client(mcp_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            if single_prompt is not None:
                text = single_prompt.strip()
                if not text:
                    raise ValueError("--prompt 不可為空白。")
                t0 = time.perf_counter()
                res = await session.call_tool(
                    "recommend_poetry", options.to_arguments(text)
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _print_results(_extract_payload(res), elapsed_ms)
                return

            print(f"\n已連線至 {mcp_url}")
            print(f"目前設定：{options.summary()}")
            print("輸入情境或畫面意境即可測試 recommend_poetry（輸入 /help 看指令，quit 離開）：")

            while True:
                try:
                    raw = await asyncio.to_thread(input, "\n提示詞> ")
                except (EOFError, KeyboardInterrupt):
                    print("\n已離開。")
                    break

                line = raw.strip()
                if not line:
                    continue
                if line.lower() in {"quit", "exit"}:
                    print("已離開。")
                    break
                if line.startswith("/"):
                    if not _handle_command(line, options, defaults):
                        print("已離開。")
                        break
                    continue

                try:
                    t0 = time.perf_counter()
                    res = await session.call_tool(
                        "recommend_poetry", options.to_arguments(line)
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    _print_results(_extract_payload(res), elapsed_ms)
                except Exception as exc:
                    print(f"查詢錯誤：{exc}", file=sys.stderr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="互動式控制台工具：輸入提示詞測試 recommend_poetry MCP Tool"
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
    parser.add_argument("--prompt", help="單次提示詞測試（省略則進入互動輸入模式）")
    parser.add_argument("--top_k", type=int, default=5, help="回傳筆數（預設 5）")
    parser.add_argument(
        "--scope",
        choices=VALID_SCOPES,
        default="poetry",
        help="檢索範圍（預設 poetry）",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=200,
        help="正文字數上限（預設 200；設 0 表示不限字數）",
    )
    parser.add_argument("--author", help="依作者篩選")
    parser.add_argument("--dynasty", help="依朝代篩選")
    parser.add_argument("--category", help="依分類篩選")
    parser.add_argument("--mood", help="附加情緒關鍵詞")
    parser.add_argument("--imagery", help="附加意象關鍵詞")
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
    options = QueryOptions(
        top_k=args.top_k,
        scope=args.scope,
        max_chars=max_chars,
        author=args.author,
        dynasty=args.dynasty,
        category=args.category,
        mood=args.mood,
        imagery=args.imagery,
    )
    defaults = QueryOptions(
        top_k=args.top_k,
        scope=args.scope,
        max_chars=max_chars,
        author=args.author,
        dynasty=args.dynasty,
        category=args.category,
        mood=args.mood,
        imagery=args.imagery,
    )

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
                defaults=defaults,
                single_prompt=args.prompt,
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
