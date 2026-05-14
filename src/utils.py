"""General utilities for loading data, chunking workloads, and hashing outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import pandas as pd


def detect_text_column(columns: Sequence[str]) -> str:
    candidates = ["review", "text", "sentence", "content", "document", "comment"]
    lower_map = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    raise ValueError(
        "Could not detect text column. Pass --text-col explicitly. "
        f"Available columns: {list(columns)}"
    )


def detect_label_column(columns: Sequence[str]) -> Optional[str]:
    candidates = ["sentiment", "label", "class", "target", "category"]
    lower_map = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def load_text_dataset(path: str, text_col: Optional[str] = None, label_col: Optional[str] = None) -> Tuple[List[str], Optional[List[str]]]:
    """Load a CSV dataset and return text documents and optional labels."""
    df = pd.read_csv(path)
    if text_col is None:
        text_col = detect_text_column(df.columns)
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found. Available columns: {list(df.columns)}")

    if label_col is None:
        label_col = detect_label_column(df.columns)

    texts = df[text_col].fillna("").astype(str).tolist()
    labels = None
    if label_col and label_col in df.columns:
        labels = df[label_col].fillna("").astype(str).tolist()
    return texts, labels


def ensure_size(texts: Sequence[str], size: int, labels: Optional[Sequence[str]] = None):
    """Return exactly `size` items, sampling with replacement if needed.

    This lets the same dataset be scaled to larger experimental workloads without
    requiring a separate large corpus.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not texts:
        raise ValueError("dataset is empty")

    out_texts = [texts[i % len(texts)] for i in range(size)]
    if labels is None:
        return out_texts, None
    out_labels = [labels[i % len(labels)] for i in range(size)]
    return out_texts, out_labels


def make_chunks(items: Sequence[str], chunk_size: int) -> List[Tuple[int, List[str]]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks: List[Tuple[int, List[str]]] = []
    chunk_id = 0
    for start in range(0, len(items), chunk_size):
        chunks.append((chunk_id, list(items[start : start + chunk_size])))
        chunk_id += 1
    return chunks


def split_static(items: Sequence[str], workers: int) -> List[Tuple[int, List[str]]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    n = len(items)
    partitions: List[Tuple[int, List[str]]] = []
    for worker_id in range(workers):
        start = (worker_id * n) // workers
        end = ((worker_id + 1) * n) // workers
        partitions.append((worker_id, list(items[start:end])))
    return partitions


def hash_outputs(outputs: Iterable[str]) -> str:
    h = hashlib.sha256()
    for item in outputs:
        h.update(item.encode("utf-8", errors="ignore"))
        h.update(b"\n--DOC--\n")
    return h.hexdigest()


def write_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
