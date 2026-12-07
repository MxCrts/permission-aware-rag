"""Central configuration. Every tunable lives here so evals and docs can reference one place."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = ROOT / "data" / "corpus"
    directory_path: Path = ROOT / "data" / "directory.json"
    index_dir: Path = ROOT / "data" / "index"
    log_path: Path = ROOT / "logs" / "requests.jsonl"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking (words). Most policy documents fit in one chunk; long ones are split.
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50

    # Retrieval
    top_k: int = 5
    candidate_pool: int = 20  # per retriever, before fusion
    rrf_k: int = 60  # standard RRF constant (Cormack et al., 2009)

    # Relevance gate: the LLM is called only if the best chunk is semantically close enough
    # OR one retrieved chunk contains most of the question's keywords. Otherwise we answer
    # "I don't know" for free. Calibrated on the eval set (see docs/DECISIONS.md).
    min_dense_similarity: float = 0.40
    min_lexical_coverage: float = 0.75

    # Generation
    anthropic_model: str = field(
        default_factory=lambda: os.environ.get("PARAG_ANTHROPIC_MODEL", "").strip() or "claude-haiku-5-5"
    )
    max_question_chars: int = 1000

    # API
    rate_limit_per_min: int = field(default_factory=lambda: _env_int("PARAG_RATE_LIMIT_PER_MIN", 30))
