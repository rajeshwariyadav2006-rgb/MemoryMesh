"""Embedding service and FAISS vector index for MemoryMesh."""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from memorymesh.logging_utils import get_logger
from memorymesh.models import MemoryNode

logger = get_logger(__name__)

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    faiss = None


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str, local_only: bool):
    """Load and cache SentenceTransformer model across engine instances."""
    if local_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, local_files_only=local_only)


class EmbeddingProvider:
    """Computes L2-normalized semantic embeddings using all-MiniLM-L6-v2 with safe fallback."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        local_only: bool = True,
        fallback_dim: int = 384,
    ) -> None:
        self.model_name = model_name
        self.local_only = local_only
        self.fallback_dim = fallback_dim
        self._model = None
        self._backend = "uninitialized"

    def _ensure_model(self) -> None:
        if self._backend != "uninitialized":
            return
        try:
            self._model = _load_sentence_transformer(self.model_name, self.local_only)
            self._backend = "sentence_transformers"
        except Exception as exc:
            logger.warning(
                "Falling back to deterministic hashing embeddings (%s): %s",
                self.model_name,
                exc,
            )
            self._backend = "hash_fallback"

    @property
    def backend_name(self) -> str:
        self._ensure_model()
        return self._backend

    def peek_backend(self) -> str:
        """Return current backend state without triggering lazy model loading."""
        return "sentence_transformers (lazy)" if self._backend == "uninitialized" else self._backend

    @property
    def dimension(self) -> int:
        self._ensure_model()
        if self._model is not None:
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                return int(dim)
        return self.fallback_dim

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        self._ensure_model()
        if self._backend == "sentence_transformers" and self._model is not None:
            vecs = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        return self._hash_encode(texts)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        """Deterministic char+word n-gram projection fallback if Transformer cannot load."""
        mat = np.zeros((len(texts), self.fallback_dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_.-]+", text.lower())
            features = list(tokens)
            for t in tokens:
                for i in range(max(1, len(t) - 2)):
                    features.append(t[i : i + 3])
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.fallback_dim
                sign = 1.0 if ((val >> 1) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0:
                mat[row_idx] /= norm
        return mat


class VectorIndex:
    """FAISS IndexFlatIP wrapper (cosine similarity on normalized vectors) mapped to memory IDs."""

    def __init__(self, embedder: Optional[EmbeddingProvider] = None) -> None:
        self.embedder = embedder or EmbeddingProvider()
        self._memory_ids: list[str] = []
        self._vectors: Optional[np.ndarray] = None
        self._faiss_index = None
        self._vec_cache: dict[str, tuple[str, np.ndarray]] = {}

    @staticmethod
    def _memory_text(memory: MemoryNode) -> str:
        ctx = memory.context.label()
        return (
            f"{memory.claim.subject} {memory.claim.attribute} {memory.claim.value} "
            f"[{ctx}] | {memory.content}"
        )

    def rebuild(self, memories: list[MemoryNode]) -> None:
        """Rebuild FAISS index incrementally using cached embeddings for unchanged memories."""
        self._memory_ids = [m.id for m in memories]
        if not memories:
            self._vectors = None
            self._faiss_index = None
            return

        texts = [self._memory_text(m) for m in memories]
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, (mem, text) in enumerate(zip(memories, texts)):
            cached = self._vec_cache.get(mem.id)
            if cached is None or cached[0] != text:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            encoded = self.embedder.encode(missing_texts)
            for pos, vec in zip(missing_indices, encoded):
                self._vec_cache[memories[pos].id] = (texts[pos], vec)

        vecs = np.vstack([self._vec_cache[m.id][1] for m in memories]).astype(np.float32)
        self._vectors = vecs
        if faiss is not None:
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            self._faiss_index = index

    def add(self, memory: MemoryNode) -> None:
        """Add or update a single memory vector."""
        if memory.id in self._memory_ids:
            # Update in-place by rebuilding only if already present
            idx = self._memory_ids.index(memory.id)
            vec = self.embedder.encode([self._memory_text(memory)])
            if self._vectors is not None:
                self._vectors[idx] = vec[0]
                if faiss is not None:
                    index = faiss.IndexFlatIP(self._vectors.shape[1])
                    index.add(self._vectors)
                    self._faiss_index = index
            return

        vec = self.embedder.encode([self._memory_text(memory)])
        self._memory_ids.append(memory.id)
        if self._vectors is None:
            self._vectors = vec
            if faiss is not None:
                self._faiss_index = faiss.IndexFlatIP(vec.shape[1])
                self._faiss_index.add(vec)
        else:
            self._vectors = np.vstack([self._vectors, vec])
            if self._faiss_index is not None:
                self._faiss_index.add(vec)

    def search(self, query_text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return [(memory_id, cosine_similarity)] ranked descending."""
        if not self._memory_ids or self._vectors is None:
            return []

        q_vec = self.embedder.encode([query_text])
        k = min(top_k, len(self._memory_ids))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            results: list[tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._memory_ids):
                    continue
                results.append((self._memory_ids[idx], float(max(0.0, min(1.0, score)))))
            return results

        sims = (self._vectors @ q_vec[0]).tolist()
        ranked = sorted(enumerate(sims), key=lambda pair: pair[1], reverse=True)[:k]
        return [(self._memory_ids[i], float(max(0.0, min(1.0, s)))) for i, s in ranked]

    def save(self, index_path: Path) -> None:
        """Persist FAISS index if available."""
        if faiss is not None and self._faiss_index is not None:
            index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._faiss_index, str(index_path))
