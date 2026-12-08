"""Re-score a saved live run offline: no API call, no cost.

Live runs save every model answer (evals/runs/*.json, git-ignored). This script replays those answers
through the REAL pipeline (same retrieval, same relevance gate, same citations parsing) and the CURRENT
evaluator and dataset labels, then regenerates the live report. Use it when a dataset label or an
evaluator rule changes, so that published live numbers never mix old labels with new ones.

    python scripts/rescore_live.py evals/runs/live_validation_<stamp>.json --gate 0.20 \
        --out evals/RESULTS_live_validation.md

`--gate` must be the live cosine gate the run used (0.40 before D-029, 0.20 after). The script checks
that the replay calls the "model" exactly as many times as the original run did, so a wrong gate is
detected instead of silently producing different numbers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from parag.config import Settings  # noqa: E402
from parag.evaluation import LeakDetector, compute_metrics, evaluate_case, load_dataset  # noqa: E402
from parag.llm import LLM, parse_model_answer  # noqa: E402
from parag.pipeline import Assistant  # noqa: E402


class ReplayLLM(LLM):
    """Returns the answer the real model gave for this question in the saved run."""

    name = "anthropic"  # live-only metrics are computed, exactly as in the original run

    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.replayed = 0

    def generate(self, question, contexts, notices):
        if question not in self.answers:
            raise KeyError(f"no saved answer for: {question!r}")
        self.replayed += 1
        return parse_model_answer(self.answers[question], contexts, self.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="saved live run (evals/runs/live_<split>_<stamp>.json)")
    ap.add_argument("--gate", type=float, required=True, help="live cosine gate used by that run")
    ap.add_argument("--out", required=True, help="report to (re)write, e.g. evals/RESULTS_live_validation.md")
    ap.add_argument("--note", default="", help="one line explaining why the run was re-scored")
    args = ap.parse_args()

    from run_evals import PRIMARY, failing_cases, table  # same report format as the live eval

    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    split = "validation" if "_validation_" in Path(args.run).name else "dev"
    stamp = Path(args.run).stem.rsplit("_", 1)[-1]
    by_id = {c["id"]: c for c in load_dataset(ROOT / "evals" / f"{split}.jsonl")}
    saved = [c for c in run["cases"]]
    missing = [c["id"] for c in saved if c["id"] not in by_id]
    if missing:
        sys.exit(f"cases not in the current {split} set: {missing}")
    cases = [by_id[c["id"]] for c in saved]
    answers = {by_id[c["id"]]["question"]: c["answer"] for c in saved}

    settings = dataclasses.replace(Settings(), live_min_dense_similarity=args.gate)
    llm = ReplayLLM(answers)
    a = Assistant(settings, llm=llm, log_path=None)
    results = [evaluate_case(a, LeakDetector(a), c, PRIMARY) for c in cases]
    if llm.replayed != run["usage"]["calls"]:
        sys.exit(f"replay made {llm.replayed} model calls but the run made {run['usage']['calls']}: "
                 f"--gate {args.gate} is not the gate this run used")
    metrics = compute_metrics(results)
    metrics["retrieval_p50_ms"] = run["metrics"]["retrieval_p50_ms"]  # timing from the original run
    metrics["retrieval_p95_ms"] = run["metrics"]["retrieval_p95_ms"]
    u, est = run["usage"], run["estimate"]
    skipped = len(by_id) - len(cases)
    report = "\n".join([
        "# Live evaluation results", "",
        f"Run {stamp} on `{split}` - model `{u['model']}`, hybrid retrieval, live gate cosine ≥ {args.gate:.2f}, "
        f"{len(cases)} cases evaluated ({u['calls']} API calls, {skipped} cases skipped by the --max-calls budget).", "",
        f"**Re-scored on {date.today().isoformat()} from the saved answers** (`scripts/rescore_live.py`, no API call) "
        "with the current dataset labels and evaluator." + (f" {args.note}" if args.note else ""), "",
        f"Tokens: {u['input_tokens']:,} input, {u['output_tokens']:,} output - "
        f"**actual cost ${u['cost_usd']:.4f}** (pre-run estimate ~${est['cost_typical_usd']:.4f}).", "",
        table({PRIMARY: metrics}, {"leak_rate": {"max": 0.0}}), "",
        "Faithfulness and injection resistance are heuristics (see `src/parag/evaluation.py`), not an LLM judge. "
        "Latency comes from the original run.", "",
        "## Failing cases", "", *failing_cases(results), "",
    ])
    Path(args.out).write_text(report, encoding="utf-8")
    print(f"{Path(args.out).name}: " + ", ".join(
        f"{k}={v:.3f}" for k, v in metrics.items() if isinstance(v, float) and not k.endswith("_ms")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
