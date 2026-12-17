"""Unit tests for mcp_config, extended lite_store, poetry_service, and mcp_server."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lite_store import LitePoetryStore, PoemRecord, build_lite_store
from mcp_config import load_mcp_config
from mcp_server import create_mcp_server
from poetry_service import PoetryService


class _FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def encode_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        vec = np.zeros(512, dtype=np.float32)
        vec[0] = 1.0
        return vec


def _sample_records_and_vectors() -> tuple[list[PoemRecord], np.ndarray]:
    records = [
        PoemRecord(
            id="poem-tang-1",
            title="靜夜思",
            author="李白",
            dynasty="唐",
            category="poet.tang",
            content="床前明月光，疑是地上霜。\n舉頭望明月，低頭思故鄉。",
            tags="思鄉、明月",
            translation="在夜晚看著月光思念家鄉。",
            char_count=24,
        ),
        PoemRecord(
            id="poem-song-1",
            title="水調歌頭",
            author="蘇軾",
            dynasty="宋",
            category="ci.song",
            content="明月幾時有，把酒問青天。\n但願人長久，千里共嬋娟。",
            tags="中秋、思念",
            translation="對月飲酒思念遠方親人。",
            char_count=24,
        ),
        PoemRecord(
            id="classic-lunyu-1",
            title="學而第一",
            author="孔子",
            dynasty="先秦",
            category="lunyu",
            content="學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？",
            tags="學習、交友",
            translation="學習並時常複習，不是很喜悅嗎？",
            char_count=22,
        ),
    ]
    vecs = np.zeros((3, 512), dtype=np.float32)
    vecs[0, 0] = 0.85
    vecs[0, 1] = 0.52
    vecs[1, 0] = 0.70
    vecs[1, 2] = 0.71
    vecs[2, 0] = 0.99  # highest raw similarity, but belongs to classics scope
    vecs[2, 3] = 0.14
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return records, vecs


class McpConfigTests(unittest.TestCase):
    def test_load_mcp_config_defaults_and_overrides(self) -> None:
        cfg = load_mcp_config({})
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 7001)
        self.assertEqual(cfg.transport, "streamable-http")
        self.assertEqual(cfg.onnx_threads, 2)

        custom = load_mcp_config(
            {
                "MCP_HOST": "0.0.0.0",
                "MCP_PORT": "9090",
                "MCP_TRANSPORT": "stdio",
                "POETRY_ONNX_THREADS": "4",
                "LOG_LEVEL": "debug",
            }
        )
        self.assertEqual(custom.host, "0.0.0.0")
        self.assertEqual(custom.port, 9090)
        self.assertEqual(custom.transport, "stdio")
        self.assertEqual(custom.onnx_threads, 4)
        self.assertEqual(custom.log_level, "DEBUG")

    def test_load_mcp_config_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            load_mcp_config({"MCP_PORT": "70000"})
        with self.assertRaises(ValueError):
            load_mcp_config({"MCP_TRANSPORT": "websocket"})
        with self.assertRaises(ValueError):
            load_mcp_config({"POETRY_ONNX_THREADS": "0"})


class PoetryServiceAndServerTests(unittest.TestCase):
    def test_store_get_poem_by_id_and_find_poems_pagination(self) -> None:
        records, vecs = _sample_records_and_vectors()
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            build_lite_store(store_dir, records, vecs, model_name="test-bge")
            with LitePoetryStore(store_dir) as store:
                poem = store.get_poem_by_id("poem-song-1")
                self.assertIsNotNone(poem)
                assert poem is not None
                self.assertEqual(poem["title"], "水調歌頭")
                self.assertIsNone(store.get_poem_by_id("does-not-exist"))

                # Browse without keyword + offset pagination
                page1 = store.find_poems(limit=1, offset=0)
                page2 = store.find_poems(limit=1, offset=1)
                self.assertEqual(page1[0]["id"], "poem-tang-1")
                self.assertEqual(page2[0]["id"], "poem-song-1")

                # Simplified keyword + offset
                kw_hits = store.find_poems(keyword="明月几时有", limit=5, offset=0)
                self.assertEqual([h["id"] for h in kw_hits], ["poem-song-1"])

                # Simplified partial title match + combined author/title
                title_hits = store.find_poems(title="水调", limit=5)
                self.assertEqual([h["id"] for h in title_hits], ["poem-song-1"])

                combo_hits = store.find_poems(author="李白", title="静夜", limit=5)
                self.assertEqual([h["id"] for h in combo_hits], ["poem-tang-1"])

    def test_poetry_service_scopes_clamping_and_mcp_registration(self) -> None:
        records, vecs = _sample_records_and_vectors()
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            build_lite_store(store_dir, records, vecs, model_name="test-bge")
            with LitePoetryStore(store_dir) as store:
                embedder = _FakeEmbedder()
                service = PoetryService(
                    store=store,
                    embedder=embedder,  # type: ignore[arg-type]
                    max_top_k=5,
                    max_limit=2,
                )

                # Default scope="poetry" excludes classics (lunyu)
                rec = service.recommend_poetry(
                    scene_description="夜深人靜看著月亮想家",
                    mood="思鄉",
                    imagery="明月",
                    top_k=50,
                )
                self.assertEqual(rec["scope"], "poetry")
                self.assertEqual(
                    [r["id"] for r in rec["results"]],
                    ["poem-tang-1", "poem-song-1"],
                )
                self.assertIn("情緒：思鄉", rec["query_used"])
                self.assertIn("意象：明月", rec["query_used"])

                # Classics scope includes only classics
                cls_rec = service.recommend_poetry(
                    scene_description="和朋友一起學習",
                    scope="classics",
                    top_k=5,
                )
                self.assertEqual(
                    [r["id"] for r in cls_rec["results"]],
                    ["classic-lunyu-1"],
                )

                # find_poems requires filter when scope="all"
                with self.assertRaises(ValueError):
                    service.find_poems(scope="all")

                # Limit clamped to max_limit=2
                found = service.find_poems(scope="poetry", limit=10)
                self.assertEqual(found["limit"], 2)
                self.assertEqual(found["count"], 2)

                # get_poem_by_id found / missing
                self.assertTrue(service.get_poem_by_id("poem-tang-1")["found"])
                self.assertFalse(service.get_poem_by_id("missing")["found"])

                # get_corpus_info counts
                info = service.get_corpus_info()
                self.assertEqual(info["total_poems"], 3)
                self.assertEqual(info["scopes"]["poetry"]["count"], 2)
                self.assertEqual(info["scopes"]["classics"]["count"], 1)

                # Verify MCPServer registers the 4 read-only tools
                cfg = load_mcp_config({})
                server = create_mcp_server(service, cfg)
                tools = asyncio.run(server.list_tools())
                tool_names = {tool.name for tool in tools}
                self.assertEqual(
                    tool_names,
                    {
                        "recommend_poetry",
                        "find_poems",
                        "get_poem_by_id",
                        "get_corpus_info",
                    },
                )
                for tool in tools:
                    self.assertIsNotNone(tool.annotations)
                    assert tool.annotations is not None
                    self.assertTrue(tool.annotations.read_only_hint)
                    self.assertFalse(tool.annotations.destructive_hint)


if __name__ == "__main__":
    unittest.main()
