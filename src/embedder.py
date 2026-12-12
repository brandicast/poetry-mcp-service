"""Lightweight ONNX Runtime embedder and INT8 quantization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort
from opencc import OpenCC
from tokenizers import Tokenizer

DEFAULT_REPO_ID = "Xenova/bge-small-zh-v1.5"
DEFAULT_ONNX_FILENAME = "onnx/model_int8.onnx"
DEFAULT_TOKENIZER_FILENAME = "tokenizer.json"
BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def quantize_per_row_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float vectors to per-row symmetric int8 and float32 scales."""
    arr = np.asarray(vectors, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")

    if arr.shape[0] == 0:
        return np.empty(arr.shape, dtype=np.int8), np.empty((0,), dtype=np.float32)

    max_abs = np.max(np.abs(arr), axis=-1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    quantized = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)

    if is_1d:
        return quantized[0], scales[0:1]
    return quantized, scales


def _ensure_model_file(model_dir: Path, repo_id: str, filename: str) -> Path:
    local_path = model_dir / filename
    if local_path.is_file():
        return local_path

    from huggingface_hub import hf_hub_download

    model_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(model_dir),
    )
    return Path(downloaded)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (vectors / safe_norms).astype(np.float32)


class OnnxBgeEmbedder:
    """CPU-friendly ONNX Runtime embedder for BGE Chinese models (CLS pooling)."""

    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Path,
        max_length: int = 512,
        convert_to_simplified: bool = True,
        intra_op_num_threads: int = 2,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if intra_op_num_threads < 1:
            raise ValueError("intra_op_num_threads must be positive")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self._t2s = OpenCC("t2s") if convert_to_simplified else None
        self.model_path = Path(model_path)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path,
        repo_id: str = DEFAULT_REPO_ID,
        onnx_filename: str = DEFAULT_ONNX_FILENAME,
        max_length: int = 512,
        convert_to_simplified: bool = True,
        intra_op_num_threads: int = 2,
    ) -> "OnnxBgeEmbedder":
        """Load local model files or download them from Hugging Face Hub."""
        model_dir = Path(model_dir)
        model_path = _ensure_model_file(model_dir, repo_id, onnx_filename)
        tokenizer_path = _ensure_model_file(
            model_dir, repo_id, DEFAULT_TOKENIZER_FILENAME
        )
        return cls(
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            max_length=max_length,
            convert_to_simplified=convert_to_simplified,
            intra_op_num_threads=intra_op_num_threads,
        )

    def _prepare_texts(self, texts: Iterable[str]) -> list[str]:
        if self._t2s is None:
            return [str(text) for text in texts]
        return [self._t2s.convert(str(text)) for text in texts]

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts into L2-normalized float32 CLS embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        prepared = self._prepare_texts(texts)
        encodings = self.tokenizer.encode_batch(prepared)

        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [enc.attention_mask for enc in encodings], dtype=np.int64
        )
        token_type_ids = np.asarray(
            [enc.type_ids for enc in encodings], dtype=np.int64
        )

        candidates = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        feed = {k: v for k, v in candidates.items() if k in self.input_names}
        outputs = self.session.run(None, feed)
        cls_embeddings = outputs[0][:, 0, :].astype(np.float32)
        return _l2_normalize(cls_embeddings)

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Encode document texts in chunks, optionally sorting by length for speed."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        order: list[int] | None = None
        work_texts = texts
        if sort_by_length and len(texts) > batch_size:
            order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
            work_texts = [texts[idx] for idx in order]

        chunks: list[np.ndarray] = []
        starts = range(0, len(work_texts), batch_size)
        if show_progress:
            from tqdm import tqdm

            starts = tqdm(starts, desc="Embedding", unit="batch")

        for start in starts:
            batch = work_texts[start : start + batch_size]
            chunks.append(self.encode_batch(batch))

        stacked = np.vstack(chunks).astype(np.float32)
        if order is None:
            return stacked
        restored = np.empty_like(stacked)
        restored[order] = stacked
        return restored

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single search query with the BGE retrieval instruction prefix."""
        prefixed = f"{BGE_ZH_QUERY_INSTRUCTION}{query.strip()}"
        return self.encode_batch([prefixed])[0]
