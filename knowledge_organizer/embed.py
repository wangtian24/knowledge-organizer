"""Sentence-transformers embeddings — lazily loaded, cached in ~/knowledge/models."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load_model(model_name: str, cache_dir: str):
    # Import lazily so CLI startup isn't slowed by torch import.
    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache_dir)
    return SentenceTransformer(model_name, cache_folder=cache_dir)


def embed_texts(texts: list[str], *, model_name: str, cache_dir: Path) -> np.ndarray:
    """Return an (N, D) float32 array of embeddings."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = _load_model(model_name, str(cache_dir))
    vecs = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vecs.astype(np.float32)


def embed_one(text: str, *, model_name: str, cache_dir: Path) -> np.ndarray:
    return embed_texts([text], model_name=model_name, cache_dir=cache_dir)[0]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
