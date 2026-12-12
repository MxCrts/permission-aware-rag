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

    # Chunking, in tokens of the EMBEDDING model's tokenizer (D-035). The bound applies to the indexed
    # text (title line + chunk). all-MiniLM-L6-v2 embeds at most max_seq_length = 256 tokens, 254 of
    # content after [CLS]/[SEP]; anything longer is silently truncated. 220 leaves a 34-token margin.
    # The overlap keeps the v1.0 ratio (50/300 words = 1/6): 220 / 6 ~ 37 tokens.
    chunk_size_tokens: int = 220
    chunk_overlap_tokens: int = 37

    # Retrieval
    top_k: int = 5
    candidate_pool: int = 20  # per retriever, before fusion
    rrf_k: int = 60  # standard RRF constant (Cormack et al., 2009)

    # Relevance gate: the LLM is called only if the best chunk is semantically close enough
    # OR one retrieved chunk contains most of the question's keywords. Otherwise we answer
    # "I don't know" for free. Calibrated on the eval set (see docs/DECISIONS.md).
    min_dense_similarity: float = 0.40
    min_lexical_coverage: float = 0.75
    # Live mode (real LLM): the gate is only a cost / off-topic pre-filter, the model decides whether the
    # sources answer the question. Chosen on the dev set with scripts/live_gate_sweep.py (D-029).
    # 0.20 = loose off-topic filter, >= 0.10 below the lowest-scoring answerable dev question (0.309),
    # deliberately NOT at the knee of the dev curve (0.30), which would be fitted to these 103 cases.
    live_min_dense_similarity: float = 0.20
    live_min_lexical_coverage: float = 0.75

    # Generation
    anthropic_model: str = field(
        default_factory=lambda: os.environ.get("PARAG_ANTHROPIC_MODEL", "").strip() or "claude-haiku-5-5"
    )
    max_question_chars: int = 1000

    # API
    rate_limit_per_min: int = field(default_factory=lambda: _env_int("PARAG_RATE_LIMIT_PER_MIN", 30))
