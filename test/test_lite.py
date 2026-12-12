"""Unit tests for lightweight embedder helpers and SQLite + INT8 store."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedder import OnnxBgeEmbedder, quantize_per_row_int8
from lite_store import (
    LitePoetryStore,
    PoemRecord,
    build_embedding_text,
    build_lite_store,
    extract_poem_content,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class LiteHelpersTests(unittest.TestCase):
    def test_extract_poem_content_parses_chroma_document(self) -> None:
        doc = (
            "標題: 靜夜思 | 作者: 李白 | "
            "內文: 床前明月光，疑是地上霜。\n舉頭望明月，低頭思故鄉。 | "
            "主題標籤: 思鄉、明月 | 白話翻譯: 夜晚看著明月思念故鄉。"
        )
        self.assertEqual(
            extract_poem_content(doc),
            "床前明月光，疑是地上霜。\n舉頭望明月，低頭思故鄉。",
        )

    def test_extract_poem_content_falls_back_when_markers_missing(self) -> None:
        self.assertEqual(extract_poem_content("  白日依山盡  "), "白日依山盡")

    def test_build_embedding_text_puts_tags_and_translation_first(self) -> None:
        text = build_embedding_text(
            title="靜夜思",
            author="李白",
            content="床前明月光",
            tags="思鄉",
            translation="夜晚思念家鄉。",
        )
        self.assertLess(text.index("主題標籤: 思鄉"), text.index("內文: 床前明月光"))
        self.assertLess(text.index("白話翻譯: 夜晚思念家鄉。"), text.index("內文: 床前明月光"))

    def test_quantize_per_row_int8_preserves_cosine_and_handles_zero_row(self) -> None:
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(8, 512)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        unit_vecs = raw / norms
        unit_vecs[0] = 0.0

        q_int8, scales = quantize_per_row_int8(unit_vecs)
        self.assertEqual(q_int8.dtype, np.int8)
        self.assertEqual(scales.dtype, np.float32)
        self.assertTrue(np.all(q_int8[0] == 0))

        reconstructed = q_int8.astype(np.float32) * scales[:, None]
        for idx in range(1, len(unit_vecs)):
            sim = _cosine(unit_vecs[idx], reconstructed[idx])
            self.assertGreater(sim, 0.999)

    def test_encode_documents_sort_by_length_restores_original_order(self) -> None:
        embedder = object.__new__(OnnxBgeEmbedder)
        seen_batches: list[list[str]] = []

        def fake_encode_batch(batch: list[str]) -> np.ndarray:
            seen_batches.append(batch)
            return np.asarray(
                [[float(len(text)), float(idx)] for idx, text in enumerate(batch)],
                dtype=np.float32,
            )

        embedder.encode_batch = fake_encode_batch  # type: ignore[method-assign]
        inputs = ["aaaaa", "b", "ccc", "dddd"]
        result = embedder.encode_documents(inputs, batch_size=2, sort_by_length=True)

        self.assertEqual(seen_batches, [["b", "ccc"], ["dddd", "aaaaa"]])
        self.assertEqual(result[:, 0].tolist(), [5.0, 1.0, 3.0, 4.0])


class LiteStoreTests(unittest.TestCase):
    def _sample_records_and_vectors(self) -> tuple[list[PoemRecord], np.ndarray]:
        records = [
            PoemRecord(
                id="id-1",
                title="靜夜思",
                author="李白",
                dynasty="唐",
                category="poet.tang",
                content="床前明月光，疑是地上霜。\n舉頭望明月，低頭思故鄉。",
                tags="思鄉、夜晚",
                translation="在安靜的夜晚望著月光思念故鄉。",
                char_count=24,
            ),
            PoemRecord(
                id="id-1-dup",
                title="靜夜思",
                author="李白",
                dynasty="唐",
                category="shuimotangshi",
                content="床前明月光，疑是地上霜。\n舉頭望明月，低頭思故鄉。",
                tags="思鄉、月夜",
                translation="看著月光思念遠方的家鄉。",
                char_count=24,
            ),
            PoemRecord(
                id="id-2",
                title="水調歌頭",
                author="蘇軾",
                dynasty="宋",
                category="ci.song",
                content="明月幾時有，把酒問青天。\n但願人長久，千里共嬋娟。",
                tags="中秋、思念親人",
                translation="舉杯對月，盼望親人平安長久。",
                char_count=24,
            ),
            PoemRecord(
                id="id-3",
                title="長篇古風",
                author="杜甫",
                dynasty="唐",
                category="poet.tang",
                content="秋風吹渭水，" * 60,
                tags="秋天、長詩",
                translation="描寫長安秋風的長詩。",
                char_count=360,
            ),
        ]
        vecs = np.zeros((4, 512), dtype=np.float32)
        vecs[0, 0] = 1.0
        vecs[1, 0] = 0.99
        vecs[1, 1] = 0.14
        vecs[2, 1] = 1.0
        vecs[3, 0] = 0.95
        vecs[3, 2] = 0.31
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return records, vecs

    def test_semantic_search_filters_and_deduplicates(self) -> None:
        records, vecs = self._sample_records_and_vectors()
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            build_lite_store(store_dir, records, vecs, model_name="test-model")
            with LitePoetryStore(store_dir) as store:
                q = np.zeros(512, dtype=np.float32)
                q[0] = 1.0

                deduped = store.search_semantic(
                    q, top_k=3, max_chars=100, deduplicate=True
                )
                self.assertEqual([r["id"] for r in deduped], ["id-1", "id-2"])

                not_deduped = store.search_semantic(
                    q, top_k=3, max_chars=100, deduplicate=False
                )
                self.assertEqual(
                    [r["id"] for r in not_deduped], ["id-1", "id-1-dup", "id-2"]
                )

                # Simplified Chinese author filter should hit Traditional record
                sushi_hits = store.search_semantic(q, top_k=5, author="苏轼")
                self.assertEqual([r["id"] for r in sushi_hits], ["id-2"])

                stats = store.get_stats()
                self.assertEqual(stats["total_poems"], 4)
                self.assertEqual(stats["meta"]["embedding_model"], "test-model")

    def test_keyword_search_fts5_and_short_like_with_simplified_query(self) -> None:
        records, vecs = self._sample_records_and_vectors()
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            build_lite_store(store_dir, records, vecs, model_name="test-model")
            with LitePoetryStore(store_dir) as store:
                # >= 3 chars triggers FTS5 trigram; simplified converts to traditional
                fts_hits = store.search_keyword("思故乡", limit=5)
                self.assertGreaterEqual(len(fts_hits), 1)
                self.assertEqual(fts_hits[0]["title"], "靜夜思")

                # < 3 chars falls back to LIKE
                like_hits = store.search_keyword("婵娟", limit=5)
                self.assertEqual([r["id"] for r in like_hits], ["id-2"])


if __name__ == "__main__":
    unittest.main()
