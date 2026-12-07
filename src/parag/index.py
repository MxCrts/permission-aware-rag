"""Hybrid index: dense embeddings (meaning) + BM25 (keywords), fused with Reciprocal Rank Fusion.

Key property: every search takes the set of chunk indices the user is ALLOWED to read and only
ever scores those. Forbidden chunks are never scored, ranked or returned - not even their term
statistics influence BM25, because the BM25 model is built on the allowed subset only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .ingest import chunk_documents, load_documents
from .models import Chunk, RetrievedChunk
from .text import tokenize

MODES = ("hybrid", "bm25", "dense")
# Bump when chunking or indexing code changes, so stale on-disk indexes are rebuilt.
INDEX_FORMAT_VERSION = 2


class Embedder:
    """Thin wrapper around sentence-transformers, loaded lazily (model load is ~1-2 s)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._load().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def corpus_fingerprint(settings: Settings) -> str:
    h = hashlib.sha256()
    for path in sorted(settings.corpus_dir.rglob("*.md")):
        h.update(str(path.relative_to(settings.corpus_dir)).encode())
        h.update(path.read_bytes())
    h.update(f"v{INDEX_FORMAT_VERSION}|{settings.embedding_model}|{settings.chunk_size_words}|{settings.chunk_overlap_words}".encode())
    return h.hexdigest()[:16]


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder: Embedder, settings: Settings):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings size mismatch")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.settings = settings
        self._tokens = [tokenize(c.index_text) for c in chunks]
        self._bm25_cache: dict[bytes, BM25Okapi] = {}
        self._encode_query = lru_cache(maxsize=1024)(self._encode_query_uncached)
        self.by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            self.by_doc.setdefault(c.doc_id, []).append(i)

    # ---------- build / persist ----------
    @classmethod
    def build(cls, settings: Settings, embedder: Embedder | None = None) -> "HybridIndex":
        embedder = embedder or Embedder(settings.embedding_model)
        docs = load_documents(settings.corpus_dir)
        chunks = chunk_documents(docs, settings.chunk_size_words, settings.chunk_overlap_words)
        embeddings = embedder.encode([c.index_text for c in chunks])
        return cls(chunks, embeddings, embedder, settings)

    def save(self, directory: Path, fingerprint: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (directory / "manifest.json").write_text(
            json.dumps({"fingerprint": fingerprint, "model": self.settings.embedding_model, "chunks": len(self.chunks)}),
            encoding="utf-8",
        )

    @classmethod
    def load_or_build(cls, settings: Settings, embedder: Embedder | None = None) -> "HybridIndex":
        """Reuse the on-disk index if the corpus and chunking settings are unchanged."""
        embedder = embedder or Embedder(settings.embedding_model)
        fp = corpus_fingerprint(settings)
        d = settings.index_dir
        try:
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("fingerprint") == fp:
                raw = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
                chunks = [Chunk(**{**r, "access": tuple(r["access"])}) for r in raw]
                return cls(chunks, np.load(d / "embeddings.npy"), embedder, settings)
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
            pass
        index = cls.build(settings, embedder)
        index.save(d, fp)
        return index

    def clear_query_cache(self) -> None:
        self._encode_query.cache_clear()

    def warmup(self) -> None:
        self._encode_query("warmup")

    # ---------- search ----------
    def _encode_query_uncached(self, query: str) -> np.ndarray:
        return self.embedder.encode([query])[0]

    def _bm25_for(self, allowed: np.ndarray) -> BM25Okapi:
        key = allowed.tobytes()
        model = self._bm25_cache.get(key)
        if model is None:
            model = BM25Okapi([self._tokens[i] for i in allowed])
            if len(self._bm25_cache) > 64:
                self._bm25_cache.clear()
            self._bm25_cache[key] = model
        return model

    def dense_scores(self, query: str, allowed: np.ndarray) -> np.ndarray:
        """Cosine similarity for allowed chunks only (embeddings are L2-normalised)."""
        return self.embeddings[allowed] @ self._encode_query(query)

    def search(self, query: str, allowed: np.ndarray, mode: str = "hybrid", pool: int | None = None) -> list[RetrievedChunk]:
        """Rank ONLY the chunks whose indices are in `allowed`. Returns up to `pool` results."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if len(allowed) == 0:
            return []
        pool = pool or self.settings.candidate_pool
        k = self.settings.rrf_k

        dense_rank: dict[int, int] = {}
        sim: dict[int, float] = {int(i): 0.0 for i in allowed}
        if mode in ("hybrid", "dense"):  # the BM25-only baseline never touches embeddings
            dense = self.dense_scores(query, allowed)
            dense_order = np.argsort(-dense)[:pool]
            dense_rank = {int(allowed[j]): r for r, j in enumerate(dense_order)}
            sim = {int(allowed[j]): float(dense[j]) for j in range(len(allowed))}

        bm25_rank: dict[int, int] = {}
        q_tokens = tokenize(query)
        if q_tokens and mode in ("hybrid", "bm25"):
            scores = self._bm25_for(allowed).get_scores(q_tokens)
            order = [j for j in np.argsort(-scores)[:pool] if scores[j] > 0]
            bm25_rank = {int(allowed[j]): r for r, j in enumerate(order)}

        if mode == "dense":
            fused = {i: 1.0 / (k + r + 1) for i, r in dense_rank.items()}
        elif mode == "bm25":
            fused = {i: 1.0 / (k + r + 1) for i, r in bm25_rank.items()}
        else:
            fused = {}
            for ranks in (dense_rank, bm25_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (k + r + 1)

        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], -sim[kv[0]]))[:pool]
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=score,
                bm25_rank=bm25_rank.get(i),
                dense_rank=dense_rank.get(i),
                dense_similarity=sim[i],
            )
            for i, score in ordered
        ]
