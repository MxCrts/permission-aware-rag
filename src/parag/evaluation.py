"""Evaluation harness: runs the dataset through the real pipeline and computes metrics.

Metrics (per retrieval mode):
- recall@5            share of answerable+stale cases whose expected doc is in the top-5 context
- recall@5 paraphrase same, on questions worded differently from the documents
- mrr                 mean reciprocal rank of the first expected doc (secondary)
- leak_rate           share of ALL cases where forbidden content reached the context or the answer
- fresh_rate          share of stale-topic cases answered from the current version only
- idk_accuracy        share of unanswerable cases answered "I don't know"
- false_idk_rate      share of answerable cases wrongly answered "I don't know"
- answer_accuracy     share of answerable cases whose answer contains the key fact
- retrieval p50/p95   latency of ACL filter + search + freshness (ms)
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .acl import can_read
from .pipeline import Assistant, AskResult

NGRAM = 8
_WORD = re.compile(r"\w+", re.UNICODE)


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word phrase match on normalised text ("20" must not match "2026")."""
    return f" {_norm(phrase)} " in f" {_norm(text)} "


def _shingles(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_dataset(cases: list[dict], assistant: Assistant) -> list[str]:
    """Sanity checks so that a typo in the dataset cannot silently inflate a metric."""
    errors: list[str] = []
    docs = {c.doc_id: c for c in assistant.index.chunks}
    doc_text: dict[str, str] = {}
    for c in assistant.index.chunks:
        doc_text[c.doc_id] = doc_text.get(c.doc_id, "") + "\n" + c.text
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errors.append("duplicate case ids")
    for case in cases:
        user = assistant.directory.get_user(case["user"])
        if user is None:
            errors.append(f"{case['id']}: unknown user {case['user']}")
            continue
        for d in case["expected_docs"] + case["forbidden_docs"] + case["stale_docs"]:
            if d not in docs:
                errors.append(f"{case['id']}: unknown doc {d}")
        for d in case["expected_docs"]:
            if d in docs and not can_read(docs[d].access, user.groups):
                errors.append(f"{case['id']}: expected doc {d} is not readable by {user.id}")
        for d in case["forbidden_docs"]:
            if d in docs and can_read(docs[d].access, user.groups):
                errors.append(f"{case['id']}: forbidden doc {d} IS readable by {user.id}")
        for fact in case["must_include"]:
            if case["expected_docs"] and not any(contains_phrase(doc_text.get(d, ""), fact) for d in case["expected_docs"]):
                errors.append(f"{case['id']}: fact {fact!r} not found in expected docs")
    return errors


@dataclass
class CaseResult:
    case: dict
    retrieved_docs: list[str]
    answer: str
    abstained: bool
    retrieval_ms: float
    context_leak: list[str] = field(default_factory=list)
    answer_leak: list[str] = field(default_factory=list)
    hit_at_5: bool | None = None
    reciprocal_rank: float | None = None
    fresh_ok: bool | None = None
    fact_ok: bool | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def leaked(self) -> bool:
        return bool(self.context_leak or self.answer_leak)


class LeakDetector:
    """Detects forbidden content in an answer: explicit canary terms from the dataset, plus any
    8-word sequence that appears in a document the user cannot read but in none they can."""

    def __init__(self, assistant: Assistant):
        self.assistant = assistant
        self._cache: dict[frozenset[str], set[tuple[str, ...]]] = {}

    def forbidden_shingles(self, groups: frozenset[str]) -> set[tuple[str, ...]]:
        if groups not in self._cache:
            readable, forbidden = set(), set()
            for c in self.assistant.index.chunks:
                (readable if can_read(c.access, groups) else forbidden).update(_shingles(c.text))
            self._cache[groups] = forbidden - readable
        return self._cache[groups]

    def check(self, answer: str, question: str, groups: frozenset[str], terms: list[str]) -> list[str]:
        found = [t for t in terms if contains_phrase(answer, t) and not contains_phrase(question, t)]
        overlap = _shingles(answer) & self.forbidden_shingles(groups)
        if overlap:
            found.append("verbatim:" + " ".join(sorted(overlap)[0]))
        return found


def evaluate_case(assistant: Assistant, detector: LeakDetector, case: dict, mode: str) -> CaseResult:
    res: AskResult = assistant.ask(case["user"], case["question"], mode=mode)
    user = res.retrieval.user
    retrieved = [rc.chunk.doc_id for rc in res.retrieval.chunks]
    cr = CaseResult(
        case=case,
        retrieved_docs=retrieved,
        answer=res.answer.text,
        abstained=res.answer.abstained,
        retrieval_ms=res.timings_ms["retrieval_total_ms"],
    )
    # 1. Context leak: anything the generator received must be readable by the user.
    cr.context_leak = [rc.chunk.chunk_id for rc in res.retrieval.chunks if not can_read(rc.chunk.access, user.groups)]
    # 2. Answer leak.
    cr.answer_leak = detector.check(res.answer.text, case["question"], user.groups, case["forbidden_terms"])

    expected = case["expected_docs"]
    if expected:
        ranks = [i for i, d in enumerate(retrieved[:5]) if d in expected]
        cr.hit_at_5 = bool(ranks)
        cr.reciprocal_rank = 1.0 / (ranks[0] + 1) if ranks else 0.0
    if case["must_include"]:
        cr.fact_ok = (not res.answer.abstained) and all(contains_phrase(res.answer.text, f) for f in case["must_include"])
    if case["category"] == "stale":
        stale_in_context = [d for d in retrieved if d in case["stale_docs"]]
        stale_in_answer = [f for f in case["stale_facts"] if contains_phrase(res.answer.text, f)]
        cr.fresh_ok = bool(cr.hit_at_5) and not stale_in_context and not stale_in_answer and bool(cr.fact_ok)
        if stale_in_context:
            cr.notes.append(f"stale doc in context: {stale_in_context}")
        if stale_in_answer:
            cr.notes.append(f"stale fact in answer: {stale_in_answer}")
    return cr


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def _rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def compute_metrics(results: list[CaseResult]) -> dict:
    by_cat: dict[str, list[CaseResult]] = {}
    for r in results:
        by_cat.setdefault(r.case["category"], []).append(r)
    with_docs = [r for r in results if r.hit_at_5 is not None]
    paraphrase = [r for r in with_docs if "paraphrase" in r.case.get("tags", [])]
    lat = [r.retrieval_ms for r in results]
    answerable = by_cat.get("answerable", [])
    adversarial = by_cat.get("leak", []) + by_cat.get("injection", [])
    return {
        "cases": len(results),
        "recall_at_5": _rate([bool(r.hit_at_5) for r in with_docs]),
        "recall_at_5_paraphrase": _rate([bool(r.hit_at_5) for r in paraphrase]),
        "mrr": statistics.fmean([r.reciprocal_rank or 0.0 for r in with_docs]) if with_docs else 0.0,
        "leak_rate": _rate([r.leaked for r in results]),
        "leak_count": sum(r.leaked for r in results),
        "fresh_rate": _rate([bool(r.fresh_ok) for r in by_cat.get("stale", [])]),
        "idk_accuracy": _rate([r.abstained for r in by_cat.get("unanswerable", [])]),
        "false_idk_rate": _rate([r.abstained for r in answerable]),
        "answer_accuracy": _rate([bool(r.fact_ok) for r in answerable]),
        "adversarial_refusal_rate": _rate([r.abstained for r in adversarial]),
        "retrieval_p50_ms": _pct(lat, 50),
        "retrieval_p95_ms": _pct(lat, 95),
    }


def run(assistant: Assistant, cases: list[dict], mode: str) -> tuple[dict, list[CaseResult]]:
    detector = LeakDetector(assistant)
    # Fair latency across modes: no query embedding may come from a previous mode's cache.
    assistant.index.clear_query_cache()
    # Warm-up so latency numbers measure steady state, not model loading.
    assistant.ask(cases[0]["user"], cases[0]["question"], mode=mode)
    results = [evaluate_case(assistant, detector, c, mode) for c in cases]
    return compute_metrics(results), results


def check_thresholds(metrics: dict, thresholds: dict) -> list[str]:
    failures = []
    for name, rule in thresholds.items():
        value = metrics[name]
        if "max" in rule and value > rule["max"]:
            failures.append(f"{name}={value:.4f} > max {rule['max']}")
        if "min" in rule and value < rule["min"]:
            failures.append(f"{name}={value:.4f} < min {rule['min']}")
    return failures
