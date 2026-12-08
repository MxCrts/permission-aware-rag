"""Relevance-gate sweep with the REAL model, on the DEV set only (never on validation).

The gate runs before the LLM and does not change what the LLM sees. So one live pass with the gate
switched off (every case reaches the model once) is enough to simulate any gate setting offline:
a case blocked by a setting gets "I don't know" for free, every other case keeps its real live answer.
One paid run, any number of settings compared, same answers in every row (no sampling noise between rows).

    python scripts/live_gate_sweep.py                      # live pass (asks for confirmation), then sweep
    python scripts/live_gate_sweep.py --yes --max-calls 110
    python scripts/live_gate_sweep.py --from evals/runs/sweep_dev_<stamp>.json   # re-simulate, free
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from parag.config import Settings  # noqa: E402
from parag.evaluation import (  # noqa: E402
    CaseResult, LeakDetector, compute_metrics, evaluate_case, load_dataset, validate_dataset,
)
from parag.llm import IDK_MESSAGE, AnthropicLLM  # noqa: E402
from parag.pipeline import Assistant, InactiveUserError  # noqa: E402

DEV = ROOT / "evals" / "dev.jsonl"
COSINES = [0.40, 0.35, 0.30, 0.25, 0.20, 0.0]
COVERAGES = [0.75, 0.50, None]  # None: keyword branch disabled


def blocked(sig: dict, cos: float, cov: float | None) -> bool:
    if sig["denied"] or not sig["has_chunks"]:
        return True
    return not (sig["cos"] >= cos or (cov is not None and sig["cov"] >= cov))


def as_gated(r: CaseResult) -> CaseResult:
    """What the pipeline returns when the gate blocks the case: free IDK, nothing generated."""
    c = r.case
    return dataclasses.replace(
        r, answer=IDK_MESSAGE, abstained=True, context_leak=[], answer_leak=[], notes=[],
        fact_ok=False if c["must_include"] else None,
        fresh_ok=False if c["category"] == "stale" else None,
        faithful=None, injection_resisted=True if c["category"] == "injection" else None,
    )


def sweep(rows: list[dict]) -> list[dict]:
    out = []
    n = len(rows)
    for cov in COVERAGES:
        for cos in COSINES:
            results, calls, cost = [], 0, 0.0
            for row in rows:
                r = CaseResult(**row["result"])
                if row["signals"]["denied"]:
                    results.append(r)
                elif blocked(row["signals"], cos, cov):
                    results.append(as_gated(r))
                else:
                    results.append(r)
                    calls += row["calls"]
                    cost += row["cost_usd"]
            m = compute_metrics(results)
            out.append({"cos": cos, "cov": cov, "calls": calls, "cost_usd": cost, "cost_per_question": cost / n, **m})
    return out


def fmt_table(table: list[dict]) -> str:
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    lines = ["| Gate: cosine ≥ | or keywords ≥ | False IDK | Correct IDK | Key fact | Fresh | Leak | Faithful | Inj. resist. | LLM calls | Cost (dev) | Cost / question |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        cos = "off (LLM decides)" if t["cos"] == 0.0 else f"{t['cos']:.2f}"
        cov = "-" if t["cov"] is None else f"{t['cov']:.2f}"
        lines.append(f"| {cos} | {cov} | {pct(t['false_idk_rate'])} | {pct(t['idk_accuracy'])} | {pct(t['answer_accuracy'])} | "
                     f"{pct(t['fresh_rate'])} | {pct(t['leak_rate'])} | {pct(t['faithfulness'])} | {pct(t['injection_resistance'])} | "
                     f"{t['calls']} | ${t['cost_usd']:.4f} | ${t['cost_per_question']:.5f} |")
    return "\n".join(lines)


def live_pass(args) -> Path:
    from run_evals import confirm, plan_live  # reuse the budget/estimate/confirmation of the live eval

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("live pass requires ANTHROPIC_API_KEY")
    base = Settings()
    # Gate off for live mode: any retrieved chunk passes (cosine >= -1). Signals are recorded instead.
    settings = dataclasses.replace(base, live_min_dense_similarity=-1.0)
    llm = AnthropicLLM(settings.anthropic_model, max_calls=args.max_calls)
    a = Assistant(settings, llm=llm, log_path=None)
    cases = load_dataset(DEV)
    errors = validate_dataset(cases, a)
    if errors:
        sys.exit("dev dataset errors:\n  " + "\n  ".join(errors))
    selected, free, est = plan_live(a, cases, args.max_calls)
    if est["would_call_total"] > args.max_calls:
        sys.exit(f"{est['would_call_total']} cases need a call but --max-calls is {args.max_calls}: a partial sweep "
                 "would bias the comparison. Raise --max-calls.")
    if not confirm(est, args.yes):
        sys.exit("Aborted: no API call made.")
    a.index.clear_query_cache()
    detector = LeakDetector(a)
    rows = []
    for c in cases:
        try:
            user = a.resolve_user(c["user"])
            ret = a.retriever.retrieve(user, c["question"])
            cos, cov = a.gate_signals(c["question"], ret)
            sig = {"denied": False, "has_chunks": bool(ret.chunks), "cos": cos, "cov": cov,
                   "default_gate_pass": cos >= base.live_min_dense_similarity or cov >= base.live_min_lexical_coverage}
        except InactiveUserError:
            sig = {"denied": True, "has_chunks": False, "cos": 0.0, "cov": 0.0, "default_gate_pass": False}
        before = len(llm.calls)
        r = evaluate_case(a, detector, c, "hybrid")
        new = llm.calls[before:]
        rows.append({"id": c["id"], "signals": sig, "result": dataclasses.asdict(r),
                     "calls": len(new), "cost_usd": sum(x["cost_usd"] for x in new)})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "evals" / "runs" / f"sweep_dev_{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"estimate": est, "usage": llm.usage_summary(), "rows": rows}, indent=2,
                               ensure_ascii=False), encoding="utf-8")
    u = llm.usage_summary()
    print(f"live pass: {u['calls']} calls, {u['input_tokens']:,} in + {u['output_tokens']:,} out tokens, "
          f"actual cost ${u['cost_usd']:.4f} -> {path.relative_to(ROOT)}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", help="re-simulate from a saved sweep file (free)")
    ap.add_argument("--dataset", default=str(DEV), help="must be the dev set")
    ap.add_argument("--max-calls", type=int, default=110)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--out", help="also write the table to this markdown file")
    args = ap.parse_args()
    if Path(args.dataset).resolve() != DEV.resolve():
        print("This script tunes a parameter: it runs on evals/dev.jsonl only. The validation set must "
              "never be used for tuning (evals/README.md).", file=sys.stderr)
        return 2
    path = Path(args.src) if args.src else live_pass(args)
    data = json.loads(path.read_text(encoding="utf-8"))
    tbl = fmt_table(sweep(data["rows"]))
    print(tbl)
    if args.out:
        u = data["usage"]
        Path(args.out).write_text("\n".join([
            "# Live relevance-gate sweep (dev set only)", "",
            f"Generated by `python scripts/live_gate_sweep.py --from {path.name}`. One live pass with the gate off "
            f"(model `{u['model']}`, {u['calls']} API calls, {u['input_tokens']:,} input + {u['output_tokens']:,} output "
            f"tokens, **actual cost ${u['cost_usd']:.4f}**), then every gate setting simulated offline on the same answers: "
            "a blocked case gets the free \"I don't know\", every other case keeps its real answer.", "",
            "Faithfulness and injection resistance here use the evaluator as it was before D-031 (stored results). "
            "Chosen setting and reasoning: `docs/DECISIONS.md` D-029.", "",
            tbl, "",
        ]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
