from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from faiss import IndexFlatIP

DEFAULT_DIMS = 1536

EmbeddingLike = "list[float] | np.ndarray"


class VectorStoreError(Exception):
    """Base error for vector store operations."""


class VectorStoreExistsError(VectorStoreError):
    """Raised when trying to add an ID that's already in the index."""


class VectorStoreNotFoundError(VectorStoreError):
    """Raised when trying to remove or update an ID that isn't in the index."""


class FaissVectorStore:
    """A FAISS-backed vector store for fast cosine similarity search.

    The FAISS index is an `IndexFlatIP` over L2-normalized vectors, so the
    inner product equals cosine similarity. Stores bidirectional mappings
    between memory IDs and FAISS row indices.

    Public methods are synchronous — they perform cheap numpy/faiss ops in
    memory. A wrapper (`VectorStoreManager`) exposes async versions to avoid
    blocking the event loop on large rebuilds.
    """

    def __init__(self, dimension: int = DEFAULT_DIMS) -> None:
        self.dimension = dimension
        self.index: IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.id_map: dict[int, int] = {}  # memory_id -> faiss_row
        self.reverse_map: dict[int, int] = {}  # faiss_row -> memory_id

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        """Number of actively tracked vectors."""
        return len(self.id_map)

    @property
    def raw_count(self) -> int:
        """Number of vectors physically in the FAISS index (includes soft-deleted)."""
        return int(self.index.ntotal)

    # ------------------------------------------------------------------
    # Add
    # ------------------------------------------------------------------
    def add(self, memory_id: int, embedding: list[float] | np.ndarray) -> None:
        """Add a single embedding to the index.

        Raises `VectorStoreExistsError` if `memory_id` is already tracked.
        Use `update()` to replace an existing embedding.
        """
        if memory_id in self.id_map:
            raise VectorStoreExistsError(f"memory_id {memory_id} already in index; use update()")
        vector = self._normalize(embedding)
        faiss_row = int(self.index.ntotal)
        self.index.add(vector)
        self.id_map[memory_id] = faiss_row
        self.reverse_map[faiss_row] = memory_id

    def add_many(self, items: Sequence[tuple[int, list[float] | np.ndarray]]) -> None:
        """Add many (memory_id, embedding) pairs. Raises on first duplicate."""
        if not items:
            return
        vectors: list[np.ndarray] = []
        rows: list[tuple[int, int]] = []
        for mid, emb in items:
            if mid in self.id_map:
                raise VectorStoreExistsError(f"memory_id {mid} already in index")
            vectors.append(self._normalize(emb))
            rows.append((mid, int(self.index.ntotal) + len(rows)))
        matrix = np.vstack(vectors).astype(np.float32)
        self.index.add(matrix)
        for mid, row in rows:
            self.id_map[mid] = row
            self.reverse_map[row] = mid

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self, memory_id: int, embedding: list[float] | np.ndarray) -> None:
        """Replace the embedding for `memory_id`.

        Implementation: FAISS `IndexFlatIP` does not support in-place edits.
        We mark the old row as deleted (drop from maps) and append a new row
        with the updated embedding. The old vector remains physically in the
        index but is unreachable from the id map. Use `rebuild()` to compact.
        """
        if memory_id not in self.id_map:
            raise VectorStoreNotFoundError(f"memory_id {memory_id} not in index; use add()")
        old_row = self.id_map.pop(memory_id)
        self.reverse_map.pop(old_row, None)
        vector = self._normalize(embedding)
        faiss_row = int(self.index.ntotal)
        self.index.add(vector)
        self.id_map[memory_id] = faiss_row
        self.reverse_map[faiss_row] = memory_id

    # ------------------------------------------------------------------
    # Remove (soft — vector stays physically in index, just unreachable)
    # ------------------------------------------------------------------
    def remove(self, memory_id: int) -> None:
        if memory_id not in self.id_map:
            raise VectorStoreNotFoundError(f"memory_id {memory_id} not in index")
        row = self.id_map.pop(memory_id)
        self.reverse_map.pop(row, None)

    def remove_many(self, memory_ids: list[int]) -> None:
        for mid in memory_ids:
            self.remove(mid)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: list[float] | np.ndarray,
        k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search for the k most similar vectors.

        Returns a list of `{memory_id, score}` dicts sorted by descending
        similarity. Only actively tracked vectors are returned.
        """
        if self.count == 0 or k <= 0:
            return []
        vector = self._normalize(query_embedding)
        # Fetch enough rows to survive soft-deleted ones: over-fetch by raw size
        budget = min(self.raw_count, max(k, 1))
        scores, indices = self.index.search(vector, budget)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx == -1:
                continue
            row = int(idx)
            mid = self.reverse_map.get(row)
            if mid is None:
                continue
            results.append({"memory_id": mid, "score": float(score)})
            if len(results) >= k:
                break
        # FAISS already returns in descending order for IndexFlatIP
        return results

    # ------------------------------------------------------------------
    # Rebuild (compaction: drop soft-deleted rows)
    # ------------------------------------------------------------------
    def rebuild(self) -> int:
        """Rebuild the index from tracked rows only, dropping soft-deleted ones.

        Returns the number of vectors after compaction.
        """
        if self.count == 0:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.reverse_map.clear()
            return 0
        # Pull the tracked vectors back, re-add into a fresh index
        kept_ids = list(self.id_map.keys())
        kept_vectors: list[np.ndarray] = []
        for row in [self.id_map[mid] for mid in kept_ids]:
            v = self.index.reconstruct(int(row))
            kept_vectors.append(np.asarray(v, dtype=np.float32))
        matrix = np.vstack(kept_vectors).astype(np.float32)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(matrix)
        self.id_map = {mid: i for i, mid in enumerate(kept_ids)}
        self.reverse_map = {i: mid for i, mid in enumerate(kept_ids)}
        return self.count

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path_prefix: str | os.PathLike[str]) -> None:
        """Save index + maps to `<path>.faiss` and `<path>.map.json`."""
        path = Path(path_prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}.map.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dimension": self.dimension,
                    "id_map": {str(k): v for k, v in self.id_map.items()},
                    "reverse_map": {str(k): v for k, v in self.reverse_map.items()},
                },
                f,
            )

    def load(self, path_prefix: str | os.PathLike[str]) -> bool:
        """Load index + maps from `<path>.faiss` and `<path>.map.json`.

        Returns True if files existed and loaded; False if missing (caller
        should treat missing as a fresh store).
        """
        path = Path(path_prefix)
        faiss_path = f"{path}.faiss"
        map_path = f"{path}.map.json"
        if not os.path.exists(faiss_path) or not os.path.exists(map_path):
            return False
        loaded = faiss.read_index(faiss_path)
        if not isinstance(loaded, IndexFlatIP):
            raise VectorStoreError(
                f"Persisted index is not IndexFlatIP (got {type(loaded).__name__})"
            )
        self.index = loaded
        with open(map_path, encoding="utf-8") as f:
            data = json.load(f)
        self.dimension = int(data.get("dimension", self.dimension))
        self.id_map = {int(k): int(v) for k, v in data.get("id_map", {}).items()}
        self.reverse_map = {int(k): int(v) for k, v in data.get("reverse_map", {}).items()}
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _normalize(self, embedding: list[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(embedding, dtype=np.float32)
        if arr.shape != (self.dimension,):
            raise VectorStoreError(f"Embedding has shape {arr.shape}, expected ({self.dimension},)")
        if not np.isfinite(arr).all():
            raise VectorStoreError("Embedding contains NaN or Inf")
        # L2 normalize so inner product = cosine similarity
        arr2 = arr.reshape(1, -1)
        faiss.normalize_L2(arr2)
        return arr2

    def __repr__(self) -> str:
        return (
            f"FaissVectorStore(dimension={self.dimension}, "
            f"tracked={self.count}, raw={self.raw_count})"
        )


__all__ = [
    "FaissVectorStore",
    "VectorStoreError",
    "VectorStoreExistsError",
    "VectorStoreNotFoundError",
    "DEFAULT_DIMS",
]
