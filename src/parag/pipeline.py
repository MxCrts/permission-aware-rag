"""The Assistant: identity -> retrieval (ACL first) -> relevance gate -> generation -> audit log."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .directory import Directory
from .index import HybridIndex
from .llm import IDK_MESSAGE, LLM, FakeLLM
from .models import Answer, RetrievalResult, User
from .retriever import Retriever
from .text import tokenize


class UnknownUserError(LookupError):
    pass


class InactiveUserError(PermissionError):
    pass


@dataclass
class AskResult:
    request_id: str
    answer: Answer
    retrieval: RetrievalResult
    gated: bool  # True when the relevance gate short-circuited generation
    timings_ms: dict[str, float]

    def to_dict(self) -> dict:
        """What the user sees (API body, CLI). Explicit allow-list: no ACL counters, no groups, no
        searchable-corpus size - anything that could confirm restricted content exists stays in the log."""
        return {
            "request_id": self.request_id,
            "answer": self.answer.text,
            "abstained": self.answer.abstained,
            "citations": [
                {"index": c.index, "doc_id": c.doc_id, "title": c.title, "version": c.version, "date": c.date}
                for c in self.answer.citations
            ],
            "notices": [n.message() for n in self.retrieval.notices],
            "sources": [
                {"chunk_id": rc.chunk.chunk_id, "title": rc.chunk.title, "date": rc.chunk.date, "score": round(rc.score, 5)}
                for rc in self.retrieval.chunks
            ],
            "backend": self.answer.backend,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
        }


class JsonlLogger:
    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class Assistant:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLM | None = None,
        index: HybridIndex | None = None,
        directory: Directory | None = None,
        log_path: Path | None | bool = True,
    ):
        self.settings = settings or Settings()
        self.index = index or HybridIndex.load_or_build(self.settings)
        self.directory = directory or Directory(self.settings.directory_path)
        self.retriever = Retriever(self.index)
        self.index.warmup()  # load the embedding model now, not during the first question
        # Default generator: deterministic FakeLLM, sharing the index's embedding model.
        self.llm = llm or FakeLLM(embedder=self.index.embedder)
        if log_path is True:
            log_path = self.settings.log_path
        self.logger = JsonlLogger(log_path or None)

    def resolve_user(self, user_id: str) -> User:
        user = self.directory.get_user(user_id)  # fresh lookup on every request
        if user is None:
            raise UnknownUserError(user_id)
        if not user.active:
            raise InactiveUserError(user_id)
        return user

    def gate_thresholds(self) -> tuple[float, float]:
        """(min cosine, min keyword coverage). The extractive FakeLLM cannot judge answerability, so its
        gate is stricter; a real LLM gets a looser pre-filter and decides itself (D-029)."""
        s = self.settings
        if self.llm.name == "fake":
            return s.min_dense_similarity, s.min_lexical_coverage
        return s.live_min_dense_similarity, s.live_min_lexical_coverage

    @staticmethod
    def gate_signals(question: str, retrieval: RetrievalResult) -> tuple[float, float]:
        """(best chunk cosine, best keyword coverage of the question by one retrieved chunk)."""
        if not retrieval.chunks:
            return 0.0, 0.0
        q_terms = set(tokenize(question))
        if not q_terms:
            return retrieval.top_similarity, 0.0
        cov = max(len(q_terms & set(tokenize(rc.chunk.index_text))) / len(q_terms) for rc in retrieval.chunks)
        return retrieval.top_similarity, cov

    def passes_relevance_gate(self, question: str, retrieval: RetrievalResult) -> bool:
        """Cheap check before paying for generation: is anything retrieved actually on topic?"""
        if not retrieval.chunks:
            return False
        cos, cov = self.gate_signals(question, retrieval)
        min_cos, min_cov = self.gate_thresholds()
        return cos >= min_cos or cov >= min_cov

    def ask(self, user_id: str, question: str, mode: str = "hybrid") -> AskResult:
        request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        user = self.resolve_user(user_id)
        retrieval = self.retriever.retrieve(user, question, mode=mode)

        gated = not self.passes_relevance_gate(question, retrieval)
        t_gen = time.perf_counter()
        if gated or not retrieval.chunks:
            answer = Answer(IDK_MESSAGE, [], True, self.llm.name)
        else:
            answer = self.llm.generate(question, retrieval.chunks, retrieval.notices)
        timings = dict(retrieval.timings_ms)
        timings["generation_ms"] = (time.perf_counter() - t_gen) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        result = AskResult(request_id, answer, retrieval, gated, timings)
        self.logger.write(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "user": user.id,
                "groups": sorted(user.groups),
                "question": question,
                "mode": mode,
                "backend": answer.backend,
                "searchable_chunks": retrieval.searchable_chunks,
                "filtered_by_acl": retrieval.filtered_by_acl,
                "retrieved": [
                    {
                        "chunk_id": rc.chunk.chunk_id,
                        "score": round(rc.score, 5),
                        "bm25_rank": rc.bm25_rank,
                        "dense_rank": rc.dense_rank,
                        "similarity": round(rc.dense_similarity, 4),
                    }
                    for rc in retrieval.chunks
                ],
                "dropped_superseded": retrieval.dropped_superseded,
                "notices": [n.message() for n in retrieval.notices],
                "relevance_gate": gated,
                "abstained": answer.abstained,
                "cited_docs": [c.doc_id for c in answer.citations],
                "latency_ms": {k: round(v, 2) for k, v in timings.items()},
            }
        )
        return result
