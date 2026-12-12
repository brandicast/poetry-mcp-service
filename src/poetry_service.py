"""Pure domain service layer for read-only poetry retrieval."""

from __future__ import annotations

from typing import Any

from embedder import OnnxBgeEmbedder
from lite_store import LitePoetryStore

POETRY_CATEGORIES: tuple[str, ...] = (
    "poet.tang",
    "poet.song",
    "ci.song",
    "yuanqu",
    "huajianji",
    "shijing",
    "納蘭性德",
    "shuimotangshi",
    "chuci",
    "nantang",
    "caocao",
)

CLASSICS_CATEGORIES: tuple[str, ...] = (
    "youmengying",
    "lunyu",
    "mengzi",
    "daxue",
    "zhongyong",
    "baijiaxing",
    "dizigui",
    "guwenguanzhi",
    "qianjiashi",
    "qianziwen",
    "sanzijing-new",
    "sanzijing-traditional",
    "shenglvqimeng",
    "tangshisanbaishou",
    "wenzimengqiu",
    "youxueqionglin",
    "zengguangxianwen",
    "zhuzijiaxun",
)

VALID_SCOPES = frozenset({"poetry", "classics", "all"})


class PoetryService:
    """Domain facade combining ONNX query embedding with the SQLite + INT8 store."""

    def __init__(
        self,
        store: LitePoetryStore,
        embedder: OnnxBgeEmbedder,
        max_top_k: int = 20,
        max_limit: int = 30,
    ) -> None:
        if max_top_k < 1 or max_limit < 1:
            raise ValueError("max_top_k 與 max_limit 必須大於 0。")
        self.store = store
        self.embedder = embedder
        self.max_top_k = max_top_k
        self.max_limit = max_limit

    def close(self) -> None:
        """Release underlying read-only store handles."""
        self.store.close()

    @staticmethod
    def _resolve_scope_categories(
        scope: str, category: str | None
    ) -> list[str] | None:
        normalized_scope = scope.strip().lower()
        if normalized_scope not in VALID_SCOPES:
            raise ValueError(
                f"無效的 scope：{scope}（僅支援：poetry, classics, all）"
            )
        if category and category.strip():
            return None
        if normalized_scope == "poetry":
            return list(POETRY_CATEGORIES)
        if normalized_scope == "classics":
            return list(CLASSICS_CATEGORIES)
        return None

    def recommend_poetry(
        self,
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
        """Recommend poems matching a distilled mood/scene description."""
        scene = (scene_description or "").strip()
        if not scene:
            raise ValueError("scene_description 不可空白。")

        scope_categories = self._resolve_scope_categories(scope, category)
        clamped_top_k = max(1, min(int(top_k), self.max_top_k))

        parts = [scene]
        if mood and mood.strip():
            parts.append(f"情緒：{mood.strip()}")
        if imagery and imagery.strip():
            parts.append(f"意象：{imagery.strip()}")
        query_used = "；".join(parts)

        query_vec = self.embedder.encode_query(query_used)
        hits = self.store.search_semantic(
            query_vec,
            top_k=clamped_top_k,
            author=author,
            dynasty=dynasty,
            category=category,
            categories=scope_categories,
            max_chars=max_chars,
            deduplicate=True,
        )
        for item in hits:
            if "score" in item:
                item["score"] = round(float(item["score"]), 4)

        return {
            "query_used": query_used,
            "scope": scope.strip().lower(),
            "count": len(hits),
            "results": hits,
        }

    def find_poems(
        self,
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
        """Search or browse poems by keyword, title, and/or exact metadata filters."""
        if offset < 0:
            raise ValueError("offset 不可小於 0。")

        has_filter = any(
            value and value.strip()
            for value in (keyword, title, author, dynasty, category)
        )
        normalized_scope = scope.strip().lower()
        if normalized_scope == "all" and not has_filter:
            raise ValueError(
                "請至少提供 keyword、title、author、dynasty、category 其中一項篩選條件。"
            )

        scope_categories = self._resolve_scope_categories(normalized_scope, category)
        clamped_limit = max(1, min(int(limit), self.max_limit))

        hits = self.store.find_poems(
            keyword=keyword,
            title=title,
            author=author,
            dynasty=dynasty,
            category=category,
            categories=scope_categories,
            max_chars=max_chars,
            limit=clamped_limit,
            offset=offset,
        )
        return {
            "count": len(hits),
            "limit": clamped_limit,
            "offset": offset,
            "results": hits,
        }

    def get_poem_by_id(self, poem_id: str) -> dict[str, Any]:
        """Fetch full poem details by ID."""
        cleaned = (poem_id or "").strip()
        if not cleaned:
            raise ValueError("poem_id 不可空白。")
        poem = self.store.get_poem_by_id(cleaned)
        if poem is None:
            return {"found": False, "error": f"找不到 ID 為 {cleaned} 的作品。"}
        return {"found": True, "poem": poem}

    def get_corpus_info(self) -> dict[str, Any]:
        """Return corpus totals, valid scopes, categories, dynasties, and metadata."""
        stats = self.store.get_stats()
        cat_counts: dict[str, int] = stats["categories"]
        poetry_count = sum(cat_counts.get(cat, 0) for cat in POETRY_CATEGORIES)
        classics_count = sum(cat_counts.get(cat, 0) for cat in CLASSICS_CATEGORIES)

        return {
            "total_poems": stats["total_poems"],
            "scopes": {
                "poetry": {
                    "description": "古詩、詞、曲（預設配詩範圍）",
                    "count": poetry_count,
                    "categories": list(POETRY_CATEGORIES),
                },
                "classics": {
                    "description": "經典、格言與蒙學（幽夢影、論語、四書、蒙學）",
                    "count": classics_count,
                    "categories": list(CLASSICS_CATEGORIES),
                },
                "all": {
                    "description": "全部典籍",
                    "count": stats["total_poems"],
                },
            },
            "categories": cat_counts,
            "dynasties": stats["dynasties"],
            "meta": stats["meta"],
        }
