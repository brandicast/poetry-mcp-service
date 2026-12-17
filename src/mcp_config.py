"""Configuration loader for the read-only Poetry MCP Server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_TRANSPORTS = frozenset({"streamable-http", "stdio"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class McpConfig:
    """Validated runtime configuration for Poetry MCP Server."""

    lite_dir: Path
    model_dir: Path
    onnx_threads: int
    host: str
    port: int
    transport: str
    max_top_k: int
    max_limit: int
    log_level: str


def _parse_positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必須為整數，目前為：{raw}") from exc
    if value < 1:
        raise ValueError(f"{name} 必須大於 0，目前為：{value}")
    return value


def load_mcp_config(env: Mapping[str, str] | None = None) -> McpConfig:
    """Load and validate MCP server settings from environment variables."""
    source = os.environ if env is None else env

    lite_dir = Path(
        source.get("POETRY_LITE_DIR", str(PROJECT_ROOT / "database" / "poetry_lite"))
    )
    model_dir = Path(
        source.get(
            "POETRY_MODEL_DIR", str(PROJECT_ROOT / "models" / "bge-small-zh-v1.5")
        )
    )
    onnx_threads = _parse_positive_int(
        source.get("POETRY_ONNX_THREADS", "2"), "POETRY_ONNX_THREADS"
    )
    host = source.get("MCP_HOST", "127.0.0.1").strip()
    if not host:
        raise ValueError("MCP_HOST 不可空白。")

    port = _parse_positive_int(source.get("MCP_PORT", "7001"), "MCP_PORT")
    if port > 65535:
        raise ValueError(f"MCP_PORT 必須介於 1 與 65535 之間，目前為：{port}")

    transport = source.get("MCP_TRANSPORT", "streamable-http").strip().lower()
    if transport not in VALID_TRANSPORTS:
        raise ValueError(
            f"不支援的 MCP_TRANSPORT：{transport}（僅支援：{sorted(VALID_TRANSPORTS)}）"
        )

    max_top_k = _parse_positive_int(
        source.get("POETRY_MAX_TOP_K", "20"), "POETRY_MAX_TOP_K"
    )
    max_limit = _parse_positive_int(
        source.get("POETRY_MAX_LIMIT", "30"), "POETRY_MAX_LIMIT"
    )

    log_level = source.get("LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"不支援的 LOG_LEVEL：{log_level}（僅支援：{sorted(VALID_LOG_LEVELS)}）"
        )

    return McpConfig(
        lite_dir=lite_dir,
        model_dir=model_dir,
        onnx_threads=onnx_threads,
        host=host,
        port=port,
        transport=transport,
        max_top_k=max_top_k,
        max_limit=max_limit,
        log_level=log_level,
    )
