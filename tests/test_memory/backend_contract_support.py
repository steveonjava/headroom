"""Shared helpers for running the same tests and benchmarks against every memory backend."""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

DIM = 384
_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words have similar vectors.

    Needs no model download, so contract tests and benchmarks run offline and
    give the same vectors on every machine.
    """

    def __init__(self, dimension: int = DIM) -> None:
        self._dimension = dimension

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self._dimension, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            h = hashlib.blake2b(word.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self._dimension
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            v[0] = 1.0
            return v
        return v / norm

    async def embed(self, text: str) -> np.ndarray:
        return self._vector(text)

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vector(t) for t in texts]

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return "hashing-bow"

    @property
    def max_tokens(self) -> int:
        return 512


BACKENDS = ("local", "relate")


@asynccontextmanager
async def open_backend(
    kind: str,
    root: Path,
    embedder: Any | None = None,
    **options: Any,
) -> AsyncIterator[Any]:
    """Open a backend of ``kind`` under ``root`` with a shared embedder."""
    embedder = embedder or HashingEmbedder()
    if kind == "local":
        from headroom.memory.backends.local import LocalBackend, LocalBackendConfig

        config = LocalBackendConfig(db_path=str(root / "memory.db"), vector_dimension=DIM)
        backend: Any = LocalBackend(config)
        with patch("headroom.memory.factory._create_embedder", return_value=embedder):
            await backend._ensure_initialized()
    elif kind == "relate":
        from headroom.memory.backends.relate import RelateBackend, RelateBackendConfig

        config_r = RelateBackendConfig(
            db_path=str(root / "relate"),
            vector_dimension=DIM,
            embedder=embedder,
            **options,
        )
        backend = RelateBackend(config_r)
        await backend._ensure_initialized()
    else:  # pragma: no cover - programming error
        raise ValueError(kind)
    try:
        yield backend
    finally:
        await backend.close()
