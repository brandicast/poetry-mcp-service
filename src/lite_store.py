"""Lightweight read-only SQLite (FTS5) + mmap INT8 vector store."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from opencc import OpenCC

from embedder import quantize_per_row_int8

SQLITE_FILENAME = "poetry_lite.sqlite"
VECTORS_FILENAME = "vectors.int8.npy"
SCALES_FILENAME = "scales.f32.npy"

_CONTENT_MARKER = " | 內文: "
_TAGS_MARKER = " | 主題標籤: "


@dataclass(frozen=True)
class PoemRecord:
    """Normalized poem record stored in the lightweight SQLite database."""

    id: str
    title: str
    author: str
    dynasty: str
    category: str
    content: str
    tags: str
    translation: str
    char_count: int


def extract_poem_content(document: str) -> str:
    """Extract the raw poem body from a ChromaDB formatted document string."""
    text = (document or "").strip()
    if not text:
        return ""
    start_idx = text.find(_CONTENT_MARKER)
    if start_idx >= 0:
        body = text[start_idx + len(_CONTENT_MARKER) :]
    elif text.startswith("內文: "):
        body = text[len("內文: ") :]
    else:
        body = text

    tags_idx = body.find(_TAGS_MARKER)
    if tags_idx >= 0:
        body = body[:tags_idx]
    return body.strip()


def build_embedding_text(
    title: str,
    author: str,
    content: str,
    tags: str,
    translation: str,
) -> str:
    """Build embedding text placing mood tags and translation first to avoid truncation."""
    return (
        f"主題標籤: {tags} | 白話翻譯: {translation} | "
        f"標題: {title} | 作者: {author} | 內文: {content}"
    )


def _atomic_save_npy(target_path: Path, array: np.ndarray) -> None:
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp_path, target_path)


def build_lite_store(
    output_dir: Path,
    records: list[PoemRecord],
    vectors_f32: np.ndarray,
    model_name: str,
    extra_meta: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Create SQLite + FTS5 database and per-row INT8 quantized vector files."""
    vectors = np.asarray(vectors_f32, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(records):
        raise ValueError(
            f"vectors_f32 shape {vectors.shape} does not match {len(records)} records"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / SQLITE_FILENAME
    tmp_db_path = output_dir / f"{SQLITE_FILENAME}.tmp"
    if tmp_db_path.exists():
        tmp_db_path.unlink()

    conn = sqlite3.connect(str(tmp_db_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute(
            """
            CREATE TABLE poems (
                row_idx INTEGER PRIMARY KEY,
                id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                dynasty TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                translation TEXT NOT NULL,
                char_count INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO poems (
                row_idx, id, title, author, dynasty, category,
                content, tags, translation, char_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    idx,
                    rec.id,
                    rec.title,
                    rec.author,
                    rec.dynasty,
                    rec.category,
                    rec.content,
                    rec.tags,
                    rec.translation,
                    rec.char_count,
                )
                for idx, rec in enumerate(records)
            ],
        )
        conn.execute("CREATE INDEX idx_poems_author ON poems(author)")
        conn.execute("CREATE INDEX idx_poems_dynasty ON poems(dynasty)")
        conn.execute("CREATE INDEX idx_poems_category ON poems(category)")
        conn.execute("CREATE INDEX idx_poems_char_count ON poems(char_count)")

        conn.execute(
            """
            CREATE VIRTUAL TABLE poems_fts USING fts5(
                title, author, tags, translation, content,
                content='poems', content_rowid='row_idx',
                tokenize='trigram'
            )
            """
        )
        conn.execute("INSERT INTO poems_fts(poems_fts) VALUES('rebuild')")

        conn.execute(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        meta_rows: dict[str, str] = {
            "embedding_model": model_name,
            "dimension": str(vectors.shape[1]),
            "vector_count": str(len(records)),
            "quantization": "per_row_int8",
        }
        if extra_meta:
            meta_rows.update({str(k): str(v) for k, v in extra_meta.items()})
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            list(meta_rows.items()),
        )
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_db_path, db_path)

    quantized, scales = quantize_per_row_int8(vectors)
    vectors_path = output_dir / VECTORS_FILENAME
    scales_path = output_dir / SCALES_FILENAME
    _atomic_save_npy(vectors_path, quantized)
    _atomic_save_npy(scales_path, scales)

    return {
        "sqlite": db_path,
        "vectors": vectors_path,
        "scales": scales_path,
    }


def _row_to_dict(row: sqlite3.Row, score: float | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": row["id"],
        "title": row["title"],
        "author": row["author"],
        "dynasty": row["dynasty"],
        "category": row["category"],
        "content": row["content"],
        "tags": row["tags"],
        "translation": row["translation"],
        "char_count": row["char_count"],
    }
    if score is not None:
        item["score"] = float(score)
    return item


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class LitePoetryStore:
    """Read-only SQLite + mmap INT8 vector store for low-memory poetry retrieval."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = Path(store_dir)
        db_path = self.store_dir / SQLITE_FILENAME
        vectors_path = self.store_dir / VECTORS_FILENAME
        scales_path = self.store_dir / SCALES_FILENAME

        for required in (db_path, vectors_path, scales_path):
            if not required.is_file():
                raise FileNotFoundError(f"找不到輕量資料庫檔案：{required}")

        self.conn = sqlite3.connect(
            f"file:{db_path.resolve().as_posix()}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self.vectors = np.load(vectors_path, mmap_mode="r")
        self.scales = np.load(scales_path)
        self._s2twp = OpenCC("s2twp")
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.conn.close()
        finally:
            mmap_obj = getattr(self.vectors, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

    def __enter__(self) -> "LitePoetryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _to_traditional(self, text: str) -> str:
        return self._s2twp.convert(text.strip())

    def _build_sql_filters(
        self,
        *,
        table_alias: str = "",
        title: str | None = None,
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        categories: list[str] | None = None,
        max_chars: int | None = None,
    ) -> tuple[str, list[Any]]:
        prefix = f"{table_alias}." if table_alias else ""
        clauses: list[str] = []
        params: list[Any] = []

        if title and title.strip():
            clauses.append(f"{prefix}title LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(self._to_traditional(title))}%")
        if author and author.strip():
            clauses.append(f"{prefix}author = ?")
            params.append(self._to_traditional(author))
        if dynasty and dynasty.strip():
            clauses.append(f"{prefix}dynasty = ?")
            params.append(self._to_traditional(dynasty))
        if category and category.strip():
            clauses.append(f"{prefix}category = ?")
            params.append(self._to_traditional(category))
        elif categories:
            normalized = [
                self._to_traditional(cat) for cat in categories if cat and cat.strip()
            ]
            if normalized:
                placeholders = ",".join("?" for _ in normalized)
                clauses.append(f"{prefix}category IN ({placeholders})")
                params.extend(normalized)
        if max_chars is not None:
            if max_chars < 1:
                raise ValueError("max_chars 必須大於 0。")
            clauses.append(f"{prefix}char_count <= ?")
            params.append(max_chars)

        if not clauses:
            return "", []
        return " AND ".join(clauses), params

    def _top_k_from_scores(
        self,
        row_indices: np.ndarray,
        scores: np.ndarray,
        k: int,
    ) -> list[tuple[int, float]]:
        count = len(scores)
        if count == 0:
            return []
        if count <= k:
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            order = part[np.argsort(-scores[part])]
        return [(int(row_indices[i]), float(scores[i])) for i in order]

    def _fetch_rows_by_idx(self, row_indices: list[int]) -> dict[int, sqlite3.Row]:
        if not row_indices:
            return {}
        placeholders = ",".join("?" for _ in row_indices)
        rows = self.conn.execute(
            f"""
            SELECT row_idx, id, title, author, dynasty, category,
                   content, tags, translation, char_count
            FROM poems
            WHERE row_idx IN ({placeholders})
            """,
            row_indices,
        ).fetchall()
        return {int(row["row_idx"]): row for row in rows}

    def search_semantic(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        categories: list[str] | None = None,
        max_chars: int | None = None,
        deduplicate: bool = True,
        chunk_size: int = 16384,
    ) -> list[dict[str, Any]]:
        """Rank poems by cosine similarity against mmap'd INT8 vectors."""
        if top_k < 1:
            raise ValueError("top_k 必須大於 0。")
        if chunk_size < 1:
            raise ValueError("chunk_size 必須大於 0。")

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        total_vectors = self.vectors.shape[0]
        if total_vectors == 0:
            return []

        where_sql, params = self._build_sql_filters(
            author=author,
            dynasty=dynasty,
            category=category,
            categories=categories,
            max_chars=max_chars,
        )

        candidate_k = max(top_k * 4, 30) if deduplicate else top_k
        top_candidates: list[tuple[int, float]] = []

        if where_sql:
            matched_rows = self.conn.execute(
                f"SELECT row_idx FROM poems WHERE {where_sql} ORDER BY row_idx",
                params,
            ).fetchall()
            if not matched_rows:
                return []
            matched_indices = np.asarray(
                [int(r["row_idx"]) for r in matched_rows], dtype=np.int64
            )
            candidate_k = min(candidate_k, len(matched_indices))
            for start in range(0, len(matched_indices), chunk_size):
                idx_chunk = matched_indices[start : start + chunk_size]
                chunk_scores = (
                    self.vectors[idx_chunk].astype(np.float32) @ q
                ) * self.scales[idx_chunk]
                top_candidates.extend(
                    self._top_k_from_scores(idx_chunk, chunk_scores, candidate_k)
                )
        else:
            candidate_k = min(candidate_k, total_vectors)
            for start in range(0, total_vectors, chunk_size):
                end = min(start + chunk_size, total_vectors)
                idx_chunk = np.arange(start, end, dtype=np.int64)
                chunk_scores = (
                    self.vectors[start:end].astype(np.float32) @ q
                ) * self.scales[start:end]
                top_candidates.extend(
                    self._top_k_from_scores(idx_chunk, chunk_scores, candidate_k)
                )

        top_candidates.sort(key=lambda pair: pair[1], reverse=True)
        top_candidates = top_candidates[:candidate_k]

        rows_by_idx = self._fetch_rows_by_idx([idx for idx, _ in top_candidates])
        results: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for row_idx, score in top_candidates:
            row = rows_by_idx.get(row_idx)
            if row is None:
                continue
            if deduplicate:
                dedup_key = (row["author"], row["title"])
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
            results.append(_row_to_dict(row, score=score))
            if len(results) >= top_k:
                break
        return results

    def search_keyword(
        self,
        keyword: str,
        limit: int = 10,
        offset: int = 0,
        title: str | None = None,
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        categories: list[str] | None = None,
        max_chars: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search poems by exact keyword via FTS5 trigram (>=3 chars) or LIKE fallback."""
        if limit < 1:
            raise ValueError("limit 必須大於 0。")
        if offset < 0:
            raise ValueError("offset 不可小於 0。")
        normalized_kw = self._to_traditional(keyword)
        if not normalized_kw:
            raise ValueError("查詢關鍵字不可空白。")

        where_sql, filter_params = self._build_sql_filters(
            table_alias="p",
            title=title,
            author=author,
            dynasty=dynasty,
            category=category,
            categories=categories,
            max_chars=max_chars,
        )

        if len(normalized_kw) >= 3:
            escaped_fts = normalized_kw.replace('"', '""')
            fts_query = f'"{escaped_fts}"'
            sql = """
                SELECT p.row_idx, p.id, p.title, p.author, p.dynasty, p.category,
                       p.content, p.tags, p.translation, p.char_count
                FROM poems_fts
                JOIN poems AS p ON p.row_idx = poems_fts.rowid
                WHERE poems_fts MATCH ?
            """
            params: list[Any] = [fts_query]
            if where_sql:
                sql += f" AND {where_sql}"
                params.extend(filter_params)
            sql += " ORDER BY bm25(poems_fts), p.row_idx LIMIT ? OFFSET ?"
            params.extend((limit, offset))
        else:
            like_pattern = f"%{_escape_like(normalized_kw)}%"
            sql = """
                SELECT p.row_idx, p.id, p.title, p.author, p.dynasty, p.category,
                       p.content, p.tags, p.translation, p.char_count
                FROM poems AS p
                WHERE (
                    p.title LIKE ? ESCAPE '\\'
                    OR p.author LIKE ? ESCAPE '\\'
                    OR p.tags LIKE ? ESCAPE '\\'
                    OR p.translation LIKE ? ESCAPE '\\'
                    OR p.content LIKE ? ESCAPE '\\'
                )
            """
            params = [like_pattern] * 5
            if where_sql:
                sql += f" AND {where_sql}"
                params.extend(filter_params)
            sql += " ORDER BY p.row_idx LIMIT ? OFFSET ?"
            params.extend((limit, offset))

        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_poem_by_id(self, poem_id: str) -> dict[str, Any] | None:
        """Fetch a single poem record by its unique ID."""
        cleaned = poem_id.strip()
        if not cleaned:
            raise ValueError("poem_id 不可空白。")
        row = self.conn.execute(
            """
            SELECT row_idx, id, title, author, dynasty, category,
                   content, tags, translation, char_count
            FROM poems
            WHERE id = ?
            """,
            (cleaned,),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def find_poems(
        self,
        *,
        keyword: str | None = None,
        title: str | None = None,
        author: str | None = None,
        dynasty: str | None = None,
        category: str | None = None,
        categories: list[str] | None = None,
        max_chars: int | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Browse poems by metadata filters and optional keyword."""
        if limit < 1:
            raise ValueError("limit 必須大於 0。")
        if offset < 0:
            raise ValueError("offset 不可小於 0。")
        if keyword and keyword.strip():
            return self.search_keyword(
                keyword,
                limit=limit,
                offset=offset,
                title=title,
                author=author,
                dynasty=dynasty,
                category=category,
                categories=categories,
                max_chars=max_chars,
            )

        where_sql, params = self._build_sql_filters(
            title=title,
            author=author,
            dynasty=dynasty,
            category=category,
            categories=categories,
            max_chars=max_chars,
        )
        sql = """
            SELECT row_idx, id, title, author, dynasty, category,
                   content, tags, translation, char_count
            FROM poems
        """
        if where_sql:
            sql += f" WHERE {where_sql}"
        sql += " ORDER BY row_idx LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_stats(self) -> dict[str, Any]:
        """Return total count, category breakdown, dynasty breakdown, and metadata."""
        total = int(self.conn.execute("SELECT COUNT(*) FROM poems").fetchone()[0])
        categories = {
            row["category"]: int(row["cnt"])
            for row in self.conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM poems GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
        }
        dynasties = {
            row["dynasty"]: int(row["cnt"])
            for row in self.conn.execute(
                "SELECT dynasty, COUNT(*) AS cnt FROM poems GROUP BY dynasty ORDER BY cnt DESC"
            ).fetchall()
        }
        meta = {
            row["key"]: row["value"]
            for row in self.conn.execute("SELECT key, value FROM meta").fetchall()
        }
        return {
            "total_poems": total,
            "categories": categories,
            "dynasties": dynasties,
            "meta": meta,
        }
