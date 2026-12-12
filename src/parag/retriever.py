"""Retrieval pipeline: resolve groups -> ACL filter -> hybrid search -> freshness -> top-k."""

from __future__ import annotations

import time

from .acl import allowed_indices
from .freshness import apply_freshness
from .index import HybridIndex
from .models import RetrievalResult, User


class Retriever:
    def __init__(self, index: HybridIndex):
        self.index = index

    def retrieve(self, user: User, query: str, mode: str = "hybrid", top_k: int | None = None) -> RetrievalResult:
        top_k = top_k or self.index.settings.top_k
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        allowed = allowed_indices(self.index.chunks, user)  # acl decides: user resolved per request, inactive -> nothing
        timings["acl_filter_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        candidates = self.index.search(query, allowed, mode=mode)
        timings["search_ms"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        fresh, notices, dropped = apply_freshness(query, candidates, self.index, user, top_k, mode=mode)
        timings["freshness_ms"] = (time.perf_counter() - t2) * 1000

        timings["retrieval_total_ms"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            user=user,
            query=query,
            mode=mode,
            chunks=fresh[:top_k],
            notices=notices,
            searchable_chunks=int(len(allowed)),
            filtered_by_acl=len(self.index.chunks) - int(len(allowed)),
            dropped_superseded=dropped,
            timings_ms=timings,
        )
