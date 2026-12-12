"""Freshness: never let an outdated version silently answer.

For each retrieved chunk whose document has been superseded:
- if the user can read the latest version: drop the old chunk, make sure the latest version is
  in the context (inserted at the old chunk's rank), and emit a version-conflict notice. The inserted
  chunk carries ITS OWN fused score, retriever ranks and cosine similarity, never the old chunk's
  (D-035): the relevance gate and the logs must judge the text that is actually sent to the model;
- otherwise: keep the old chunk but attach a warning notice (we never reveal a newer document
  the user cannot read).
"""

from __future__ import annotations

from .acl import user_can_read
from .index import HybridIndex
from .models import FreshnessNotice, RetrievedChunk, User
from .text import tokenize


def _own_result(chunk_id: str, results: list[RetrievedChunk], index: HybridIndex, query: str, mode: str) -> RetrievedChunk:
    """The chunk's own retrieval result: taken from the candidates if it is one of them; otherwise it
    was outside both candidate pools, so its fused score is 0 and only its cosine is computed (not in
    the BM25-only baseline, which never uses embeddings)."""
    for r in results:
        if r.chunk.chunk_id == chunk_id:
            return r
    i = index.chunk_pos[chunk_id]
    sim = index.similarity(query, i) if mode in ("hybrid", "dense") else 0.0
    return RetrievedChunk(chunk=index.chunks[i], score=0.0, dense_similarity=sim)


def apply_freshness(
    query: str, results: list[RetrievedChunk], index: HybridIndex, user: User, top_k: int, mode: str = "hybrid"
) -> tuple[list[RetrievedChunk], list[FreshnessNotice], list[str]]:
    """Walk candidates in rank order until `top_k` fresh chunks are collected. Only superseded
    chunks that would have reached the top-k produce a notice (no noise from low ranks)."""
    out: list[RetrievedChunk] = []
    notices: dict[str, FreshnessNotice] = {}
    dropped: list[str] = []
    present: set[str] = set()  # chunk ids already in `out`

    for r in results:
        if len(out) >= top_k:
            break
        c = r.chunk
        if not c.is_superseded:
            if c.chunk_id not in present:
                out.append(r)
                present.add(c.chunk_id)
            continue
        new_ids = index.by_doc.get(c.superseded_by or "", [])
        new_chunks = [index.chunks[i] for i in new_ids]
        if new_chunks and user_can_read(user, new_chunks[0].access):
            dropped.append(c.chunk_id)
            notices.setdefault(
                c.doc_id,
                FreshnessNotice(c.doc_id, c.source_label(), new_chunks[0].doc_id, new_chunks[0].source_label()),
            )
            if not any(i_c.chunk_id in present for i_c in new_chunks):
                # Bring in the best-matching chunk of the current version, at the old chunk's rank.
                # Lexical overlap keeps this step embedding-free (so the BM25 baseline stays pure).
                q = set(tokenize(query))
                best_chunk = max(new_chunks, key=lambda ch: (len(q & set(tokenize(ch.index_text))), -ch.position))
                out.append(_own_result(best_chunk.chunk_id, results, index, query, mode))
                present.add(best_chunk.chunk_id)
        else:
            notices.setdefault(c.doc_id, FreshnessNotice(c.doc_id, c.source_label(), None, None))
            out.append(r)
    return out, list(notices.values()), dropped
