r"""Standalone API smoke/integration test script for the Poetry MCP Server.

Usage:
    # 1) 自動啟動臨時 MCP Server 並測試所有 API（最方便）：
    .\.venv\Scripts\python.exe test\test_mcp_api.py --auto-start

    # 2) 測試已在背景或 Docker 執行的 MCP Server：
    .\.venv\Scripts\python.exe test\test_mcp_api.py --url http://127.0.0.1:8090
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
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = PROJECT_ROOT / "src" / "mcp_server.py"
EXPECTED_TOOLS = {
    "recommend_poetry",
    "find_poems",
    "get_poem_by_id",
    "get_corpus_info",
}


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _normalize_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if cleaned.endswith("/mcp"):
        cleaned = cleaned[:-4]
    return cleaned


def _extract_payload(result: Any) -> dict[str, Any]:
    if getattr(result, "is_error", False) or getattr(result, "isError", False):
        texts = [b.text for b in result.content if getattr(b, "text", None)]
        raise AssertionError(f"MCP tool returned error: {' '.join(texts)}")
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    texts = [b.text for b in result.content if getattr(b, "text", None)]
    return json.loads("\n".join(texts))


def _check_health(base_url: str, timeout: float) -> dict[str, Any]:
    health_url = f"{base_url}/health"
    with urllib.request.urlopen(health_url, timeout=timeout) as resp:
        assert resp.status == 200, f"Expected HTTP 200, got {resp.status}"
        data = json.loads(resp.read().decode("utf-8"))
    assert data.get("status") == "ok", f"Unexpected /health payload: {data}"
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


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


async def _run_mcp_checks(mcp_url: str) -> tuple[int, int]:
    passed = 0
    total_checks = 5  # /health checked synchronously before MCP session

    async with streamable_http_client(mcp_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Check 2: list_tools
            print("\n[2/6] 檢查 MCP list_tools() ...")
            tools_result = await session.list_tools()
            names = {tool.name for tool in tools_result.tools}
            assert EXPECTED_TOOLS.issubset(names), (
                f"缺少工具：{EXPECTED_TOOLS - names}（實際：{sorted(names)}）"
            )
            print(f"  PASS - 已註冊工具：{sorted(names)}")
            passed += 1

            # Check 3: get_corpus_info
            print("\n[3/6] 測試 Tool: get_corpus_info ...")
            t0 = time.perf_counter()
            info = _extract_payload(await session.call_tool("get_corpus_info", {}))
            ms = (time.perf_counter() - t0) * 1000.0
            assert info["total_poems"] > 0, "total_poems 必須大於 0"
            print(
                f"  PASS ({ms:.1f} ms) - 總筆數={info['total_poems']}, "
                f"poetry={info['scopes']['poetry']['count']}, "
                f"classics={info['scopes']['classics']['count']}, "
                f"朝代={list(info['dynasties'].keys())}"
            )
            passed += 1

            # Check 4: recommend_poetry (2 realistic scenarios)
            print("\n[4/6] 測試 Tool: recommend_poetry（照片與對話意境配詩）...")
            scenarios = [
                {
                    "label": "雨後老巷照片",
                    "args": {
                        "scene_description": "傍晚下過小雨的安靜老巷，路燈倒映在積水上，微涼但內心平靜",
                        "mood": "孤寂平靜",
                        "imagery": "細雨、黃昏、街燈",
                        "top_k": 3,
                    },
                },
                {
                    "label": "山頂雲海日出",
                    "args": {
                        "scene_description": "清晨登上山頂看見雲海翻湧與金色日出，胸懷開闊",
                        "mood": "豪邁開闊",
                        "top_k": 3,
                    },
                },
            ]
            for scenario in scenarios:
                t0 = time.perf_counter()
                rec = _extract_payload(
                    await session.call_tool("recommend_poetry", scenario["args"])
                )
                ms = (time.perf_counter() - t0) * 1000.0
                assert rec["count"] >= 1, f"{scenario['label']} 未回傳結果"
                print(f"  [{scenario['label']}] {ms:.1f} ms -> {rec['count']} 筆：")
                for idx, item in enumerate(rec["results"], start=1):
                    print(
                        f"    {idx}. 《{item['title']}》— {item['author']} "
                        f"({item['dynasty']}/{item['category']}) score={item['score']} | "
                        f"{_first_line(item['content'])}"
                    )
            print("  PASS - 語意配詩測試通過")
            passed += 1

            # Check 5: find_poems (FTS5 + author filter + short LIKE)
            print("\n[5/6] 測試 Tool: find_poems（簡轉繁關鍵字／作者／短詞）...")
            kw_res = _extract_payload(
                await session.call_tool(
                    "find_poems", {"keyword": "明月几时有", "limit": 2}
                )
            )
            assert kw_res["count"] >= 1, "FTS5 關鍵字 '明月几时有' 應至少命中 1 筆"
            sample_id = kw_res["results"][0]["id"]
            print(
                f"  FTS5 '明月几时有' -> 《{kw_res['results'][0]['title']}》"
                f"（{kw_res['results'][0]['author']}，id={sample_id}）"
            )

            author_res = _extract_payload(
                await session.call_tool("find_poems", {"author": "李白", "limit": 3})
            )
            assert author_res["count"] >= 1, "作者 '李白' 應至少命中 1 筆"
            print(
                f"  作者 '李白' -> {[r['title'] for r in author_res['results']]}"
            )

            short_res = _extract_payload(
                await session.call_tool(
                    "find_poems", {"keyword": "婵娟", "limit": 2}
                )
            )
            assert short_res["count"] >= 1, "短關鍵字 '婵娟' 應至少命中 1 筆"
            print(
                f"  短詞 '婵娟' -> {[r['title'] for r in short_res['results']]}"
            )
            print("  PASS - 精準檢索測試通過")
            passed += 1

            # Check 6: get_poem_by_id (valid & invalid)
            print("\n[6/6] 測試 Tool: get_poem_by_id（有效與無效 ID）...")
            valid_poem = _extract_payload(
                await session.call_tool("get_poem_by_id", {"poem_id": sample_id})
            )
            assert valid_poem["found"] is True, f"應找到 {sample_id}"
            poem = valid_poem["poem"]
            print(
                f"  有效 ID -> 《{poem['title']}》— {poem['author']} "
                f"| tags={poem['tags']}"
            )

            missing_poem = _extract_payload(
                await session.call_tool(
                    "get_poem_by_id", {"poem_id": "non-existent-id-000"}
                )
            )
            assert missing_poem["found"] is False, "無效 ID 應回傳 found=False"
            print(f"  無效 ID -> found={missing_poem['found']} ({missing_poem['error']})")
            print("  PASS - 單筆取得測試通過")
            passed += 1

    return passed, total_checks


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="測試 Poetry MCP Server 所有 HTTP 與 MCP 工具端點"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8090",
        help="MCP Server 基底網址（預設 http://127.0.0.1:8090）",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="自動啟動本地 src/mcp_server.py 進行測試並在結束後關閉",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="使用 --auto-start 時綁定的臨時埠號（預設 0 表示自動挑選空閒埠）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="等待伺服器與請求的逾時秒數（預設 15）",
    )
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

    mcp_url = f"{base_url}/mcp"
    passed = 0
    total = 6

    try:
        print(f"[1/6] 檢查 GET {base_url}/health ...")
        if proc is not None:
            health = _wait_for_health(proc, base_url, timeout=args.timeout)
        else:
            health = _check_health(base_url, timeout=args.timeout)
        print(f"  PASS - {health}")
        passed += 1

        mcp_passed, _ = asyncio.run(_run_mcp_checks(mcp_url))
        passed += mcp_passed
        print(f"\n=== 全部 API 測試完成：{passed}/{total} 通過 ===")
        return 0
    except Exception as exc:
        print(f"\n=== API 測試失敗（已通過 {passed}/{total}）：{exc} ===", file=sys.stderr)
        return 1
    finally:
        if proc is not None:
            _stop_process_tree(proc)


if __name__ == "__main__":
    raise SystemExit(main())
