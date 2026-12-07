"""Diagnose false "I don't know" answers on the DEV set (never run this on validation).

For every answerable case that abstains, print: question, cause (relevance gate vs generator),
rank of the expected chunk, and the signals the decision is based on. Also prints the same
signals' range on unanswerable cases, which is what bounds how far thresholds can move.

    python scripts/analyze_refusals.py [--ids answerable-40,paraphrase-01]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parag.evaluation import load_dataset  # noqa: E402
from parag.llm import _sentences  # noqa: E402
from parag.pipeline import Assistant  # noqa: E402
from parag.text import tokenize  # noqa: E402


def signals(a: Assistant, case: dict) -> dict:
    user = a.resolve_user(case["user"])
    res = a.ask(case["user"], case["question"])
    r = res.retrieval
    docs = [rc.chunk.doc_id for rc in r.chunks]
    exp = case["expected_docs"][0] if case["expected_docs"] else None
    q = set(tokenize(case["question"]))
    lex = max((len(q & set(tokenize(rc.chunk.index_text))) / len(q) for rc in r.chunks), default=0.0)
    sents = [f"{rc.chunk.title}. {s}" for rc in r.chunks for _, s in _sentences(rc.chunk.text)]
    best = float((a.index.embedder.encode(sents) @ a.index.embedder.encode([case["question"]])[0]).max()) if sents else 0.0
    del user
    return {
        "id": case["id"], "question": case["question"], "abstained": res.answer.abstained,
        "cause": "relevance gate" if res.gated else ("generator" if res.answer.abstained else "-"),
        "expected": exp, "rank": docs.index(exp) + 1 if exp in docs else None,
        "top_cos": r.top_similarity, "lex_cov": lex, "best_sent": best,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dev.jsonl"))
    ap.add_argument("--ids", default="")
    args = ap.parse_args()
    if "validation" in Path(args.dataset).name:
        print("Refusing: the validation set must never be used for tuning.", file=sys.stderr)
        return 2
    a = Assistant(log_path=None)
    cases = load_dataset(Path(args.dataset))
    ids = set(filter(None, args.ids.split(",")))
    print("| Case | Question | Cause | Expected chunk (rank) | Top cosine | Keyword cov. | Best sentence cos. |")
    print("|---|---|---|---|---|---|---|")
    for c in cases:
        if ids and c["id"] not in ids:
            continue
        if not ids and not (c["category"] == "answerable"):
            continue
        s = signals(a, c)
        if not ids and not s["abstained"]:
            continue
        print(f"| {s['id']} | {s['question']} | {s['cause']} | {s['expected']} ({s['rank']}) | "
              f"{s['top_cos']:.3f} | {s['lex_cov']:.2f} | {s['best_sent']:.3f} |")
    un = [signals(a, c) for c in cases if c["category"] == "unanswerable"]
    print(f"\nUnanswerable cases: top cosine max {max(u['top_cos'] for u in un):.3f}, "
          f"best sentence cosine max {max(u['best_sent'] for u in un):.3f} "
          f"({max(un, key=lambda u: u['best_sent'])['id']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
