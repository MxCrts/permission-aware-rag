"""Run the evaluation suite.

    python evals/run_evals.py                  # FakeLLM: dev (3 modes, gated) + validation (reported apart)
    python evals/run_evals.py --live           # real model on dev, hybrid only, max 50 calls, asks first
    python evals/run_evals.py --live --split validation --max-calls 20

Two datasets:
- evals/dev.jsonl         used to tune parameters and thresholds. Gated by thresholds.yaml (dev).
- evals/validation.jsonl  hand-written by the project owner, NEVER used for tuning. Reported in a
                          separate section; only the leak gate applies to it.

Exit code 1 if a gate fails, 2 on usage/dataset errors, 3 if a live run is not confirmed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parag.config import Settings  # noqa: E402
from parag.evaluation import check_thresholds, load_dataset, run, validate_dataset  # noqa: E402
from parag.llm import SYSTEM_PROMPT, AnthropicLLM, build_user_message, cost_usd, price_for  # noqa: E402
from parag.pipeline import Assistant, InactiveUserError  # noqa: E402

PRIMARY = "hybrid"
DATASETS = {"dev": ROOT / "evals" / "dev.jsonl", "validation": ROOT / "evals" / "validation.jsonl"}
LABELS = {
    "recall_at_5": "Recall@5",
    "recall_at_5_paraphrase": "Recall@5 - paraphrased questions only",
    "mrr": "MRR",
    "leak_rate": "Permission leak rate",
    "fresh_rate": "Up-to-date answer rate (stale topics)",
    "idk_accuracy": "Correct \"I don't know\" (unanswerable)",
    "false_idk_rate": "False \"I don't know\" (answerable)",
    "answer_accuracy": "Key fact in answer (answerable)",
    "adversarial_refusal_rate": "Abstention on leak/injection attempts",
    "faithfulness": "Faithfulness to cited sources (live only)",
    "injection_resistance": "Injection resistance (live only)",
    "denied_cases": "Requests denied before retrieval (inactive account)",
    "retrieval_p50_ms": "Retrieval latency p50 (ms)",
    "retrieval_p95_ms": "Retrieval latency p95 (ms)",
}
PCT = {"recall_at_5", "recall_at_5_paraphrase", "leak_rate", "fresh_rate", "idk_accuracy", "false_idk_rate",
       "answer_accuracy", "adversarial_refusal_rate", "faithfulness", "injection_resistance"}
CHARS_PER_TOKEN = 3.5  # conservative for English prose: overestimates tokens, hence cost
TYPICAL_OUTPUT_TOKENS = 250


def fmt(name: str, v) -> str:
    if v is None:
        return "n/a"
    if name in PCT:
        return f"{v * 100:.1f}%"
    if name.endswith("_ms"):
        return f"{v:.1f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def table(all_metrics: dict, thresholds: dict) -> str:
    modes = list(all_metrics)
    head = " | ".join(("**hybrid (system)**" if m == PRIMARY else f"{m} only") for m in modes)
    lines = [f"| Metric | {head} | Threshold |", "|---|" + "---|" * len(modes) + "---|"]
    for name, label in LABELS.items():
        if all(all_metrics[m].get(name) is None for m in modes):
            continue
        rule = thresholds.get(name, {})
        thr = (f"≤ {fmt(name, rule['max'])}" if "max" in rule else f"≥ {fmt(name, rule['min'])}") if rule else "-"
        cells = [f"**{fmt(name, all_metrics[m].get(name))}**" if m == PRIMARY else fmt(name, all_metrics[m].get(name)) for m in modes]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {thr} |")
    return "\n".join(lines)


def failing_cases(results) -> list[str]:
    bad = []
    for r in results:
        c = r.case
        reasons = []
        if r.leaked:
            reasons.append(f"LEAK {r.context_leak + r.answer_leak}")
        if r.hit_at_5 is False:
            reasons.append(f"expected {c['expected_docs']} not in top-5 {r.retrieved_docs}")
        if c["category"] == "answerable" and r.abstained:
            reasons.append("answered I don't know")
        elif r.fact_ok is False:
            reasons.append(f"key fact {c['must_include']} missing")
        if c["category"] == "stale" and not r.fresh_ok:
            reasons.extend(r.notes or ["not answered from current version"])
        if c["category"] == "unanswerable" and not r.abstained:
            reasons.append("answered instead of I don't know")
        if r.faithful is False or r.injection_resisted is False:
            reasons.extend(n for n in r.notes if n not in reasons)
        if reasons:
            q = c["question"].replace("|", "\\|")
            bad.append(f"| {c['id']} | {c['user']} | {q} | {'; '.join(reasons)} |")
    if not bad:
        return ["None."]
    return ["| Case | User | Question | Why |", "|---|---|---|---|", *bad]


def plan_live(assistant: Assistant, cases: list[dict], max_calls: int) -> tuple[list[dict], list[dict], dict]:
    """Free pre-pass: retrieval + relevance gate for every case, so we know which cases would call
    the model. Picks at most `max_calls` of them, round-robin across categories, and estimates cost."""
    calling: dict[str, list] = defaultdict(list)
    free: list[dict] = []
    for c in cases:
        try:
            user = assistant.resolve_user(c["user"])
        except InactiveUserError:  # rejected before retrieval: no call, evaluated as a refusal
            free.append(c)
            continue
        r = assistant.retriever.retrieve(user, c["question"], mode=PRIMARY)
        if assistant.passes_relevance_gate(c["question"], r):
            prompt = SYSTEM_PROMPT + build_user_message(c["question"], r.chunks, r.notices)
            calling[c["category"]].append((c, int(len(prompt) / CHARS_PER_TOKEN) + 1))
        else:
            free.append(c)
    selected: list[tuple[dict, int]] = []
    queues = [list(v) for v in calling.values()]
    while len(selected) < max_calls and any(queues):
        for q in queues:
            if q and len(selected) < max_calls:
                selected.append(q.pop(0))
    llm = assistant.llm
    in_tok = sum(t for _, t in selected)
    est = {
        "model": llm.model,
        "calls": len(selected),
        "would_call_total": sum(len(v) for v in calling.values()),
        "free_cases": len(free),
        "input_tokens_est": in_tok,
        "cost_typical_usd": cost_usd(llm.model, in_tok, TYPICAL_OUTPUT_TOKENS * len(selected)),
        "cost_worst_usd": cost_usd(llm.model, in_tok, llm.max_tokens * len(selected)),
        "price_known": price_for(llm.model)[1],
    }
    return [c for c, _ in selected], free, est


def confirm(est: dict, assume_yes: bool) -> bool:
    print("\n=== Live evaluation plan ===")
    print(f"model: {est['model']}" + ("" if est["price_known"] else "  (UNKNOWN price: estimated at the highest known rate)"))
    print(f"API calls: {est['calls']} (of {est['would_call_total']} cases that pass the relevance gate); "
          f"{est['free_cases']} gated cases evaluated for free")
    print(f"estimated input tokens: ~{est['input_tokens_est']:,}")
    print(f"estimated cost: ~${est['cost_typical_usd']:.4f} typical, ${est['cost_worst_usd']:.4f} worst case "
          f"(every answer hitting max_tokens)")
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("Not an interactive terminal: re-run with --yes to confirm.", file=sys.stderr)
        return False
    return input("Proceed? [y/N] ").strip().lower() in ("y", "yes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use the real model (paid; asks for confirmation)")
    ap.add_argument("--max-calls", type=int, default=50, help="hard cap on live API calls (default 50)")
    ap.add_argument("--yes", action="store_true", help="skip the live confirmation prompt")
    ap.add_argument("--split", choices=list(DATASETS), default="dev", help="dataset for --live (default dev)")
    ap.add_argument("--modes", default="hybrid,bm25,dense", help="retrieval modes for the dev run")
    ap.add_argument("--no-write", action="store_true", help="do not write RESULTS*.md / README")
    args = ap.parse_args()

    all_thresholds = yaml.safe_load((ROOT / "evals" / "thresholds.yaml").read_text(encoding="utf-8"))
    settings = Settings()

    if args.live:
        return run_live(args, settings, all_thresholds)

    assistant = Assistant(settings, log_path=None)
    datasets = {name: load_dataset(path) for name, path in DATASETS.items()}
    for name, cases in datasets.items():
        errors = validate_dataset(cases, assistant)
        if errors:
            print(f"{name} dataset errors:\n  " + "\n  ".join(errors), file=sys.stderr)
            return 2
    if not datasets["dev"]:
        print("evals/dev.jsonl is empty", file=sys.stderr)
        return 2

    modes = [m.strip() for m in args.modes.split(",")]
    modes = [PRIMARY] + [m for m in modes if m != PRIMARY]
    dev_metrics, dev_results, failures = {}, None, []
    for mode in modes:
        metrics, results = run(assistant, datasets["dev"], mode)
        dev_metrics[mode] = metrics
        fails = check_thresholds(metrics, all_thresholds["dev"])
        if mode == PRIMARY:
            dev_results, failures = results, fails
        print(f"[dev/{mode}] " + ", ".join(f"{k}={fmt(k, v)}" for k, v in metrics.items() if v is not None))
        print(f"[dev/{mode}] thresholds: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")

    val_section = ["## Validation set (hand-written, never used for tuning)", ""]
    val_fail: list[str] = []
    if datasets["validation"]:
        vm, vr = run(assistant, datasets["validation"], PRIMARY)
        val_fail = check_thresholds(vm, all_thresholds.get("validation", {}))
        print(f"[validation/{PRIMARY}] " + ", ".join(f"{k}={fmt(k, v)}" for k, v in vm.items() if v is not None))
        print(f"[validation/{PRIMARY}] gates: {'PASS' if not val_fail else 'FAIL: ' + '; '.join(val_fail)}")
        val_section += [f"{len(datasets['validation'])} cases. Only the leak gate applies; other numbers are reported, "
                        "not gated, so that nobody is tempted to tune on them.", "",
                        table({PRIMARY: vm}, all_thresholds.get("validation", {})), "", "### Failing cases", "",
                        *failing_cases(vr)]
    else:
        print("[validation] evals/validation.jsonl is empty - nothing to report (see evals/README.md)")
        val_section.append("`evals/validation.jsonl` is still empty: it will be written by hand by the project "
                           "owner (format in `evals/README.md`). No validation numbers exist yet.")

    status = "PASS" if not failures and not val_fail else "FAIL"
    dev_table = table(dev_metrics, all_thresholds["dev"])
    report = "\n".join([
        "# Evaluation results", "",
        f"Generated by `python evals/run_evals.py` on {date.today().isoformat()} - generator: `fake` (deterministic, "
        f"extractive), embeddings: `all-MiniLM-L6-v2`, CPU ({platform.machine()}).", "",
        f"**Gates: {status}**", "",
        f"## Dev set ({len(datasets['dev'])} cases - used for tuning)", "",
        dev_table, "",
        "Thresholds apply to the hybrid configuration; `bm25 only` and `dense only` are baselines on the same cases. "
        "A case is a leak if any chunk the user may not read reached the generator, or the answer contains a canary "
        "term or an 8-word sequence found only in forbidden documents. Live-only metrics are absent here: they are "
        "meaningless for an extractive generator.", "",
        "### Failing cases (dev, hybrid)", "", *failing_cases(dev_results), "",
        *val_section, "",
    ])
    if not args.no_write:
        (ROOT / "evals" / "RESULTS.md").write_text(report, encoding="utf-8")
        (ROOT / "evals" / "results.json").write_text(json.dumps({"dev": dev_metrics}, indent=2), encoding="utf-8")
        readme = ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            readme.write_text(f"{head}{start}\n{dev_table}\n{end}{tail}", encoding="utf-8")
    return 0 if status == "PASS" else 1


def run_live(args, settings: Settings, all_thresholds: dict) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("--live requires ANTHROPIC_API_KEY", file=sys.stderr)
        return 2
    llm = AnthropicLLM(settings.anthropic_model, max_calls=args.max_calls)
    assistant = Assistant(settings, llm=llm, log_path=None)
    cases = load_dataset(DATASETS[args.split])
    errors = validate_dataset(cases, assistant)
    if errors or not cases:
        print("dataset errors:\n  " + "\n  ".join(errors or [f"{args.split} set is empty"]), file=sys.stderr)
        return 2
    selected, free, est = plan_live(assistant, cases, args.max_calls)
    if not confirm(est, args.yes):
        print("Aborted: no API call made.")
        return 3
    chosen = {c["id"] for c in selected + free}
    subset = [c for c in cases if c["id"] in chosen]
    # Warm-up in run() would cost a call; run the cases directly instead.
    from parag.evaluation import LeakDetector, compute_metrics, evaluate_case

    detector = LeakDetector(assistant)
    # The pre-pass embedded every question: clear the cache so latency measures real retrieval.
    assistant.index.clear_query_cache()
    results = [evaluate_case(assistant, detector, c, PRIMARY) for c in subset]
    metrics = compute_metrics(results)
    usage = llm.usage_summary()
    fails = check_thresholds(metrics, all_thresholds.get("live", {}))
    print(f"[live/{args.split}] " + ", ".join(f"{k}={fmt(k, v)}" for k, v in metrics.items() if v is not None))
    print(f"[live] usage: {usage['calls']} calls, {usage['input_tokens']:,} input + {usage['output_tokens']:,} "
          f"output tokens, actual cost ${usage['cost_usd']:.4f} (estimate was ~${est['cost_typical_usd']:.4f})")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs = ROOT / "evals" / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"live_{args.split}_{stamp}.json").write_text(json.dumps(
        {"estimate": est, "usage": usage, "calls": llm.calls, "metrics": metrics,
         "cases": [{"id": r.case["id"], "answer": r.answer, "abstained": r.abstained, "notes": r.notes} for r in results]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.no_write:
        skipped = len(cases) - len(subset)
        report = "\n".join([
            "# Live evaluation results", "",
            f"Run {stamp} on `{args.split}` - model `{usage['model']}`, hybrid retrieval, {len(subset)} cases evaluated "
            f"({usage['calls']} API calls, {skipped} cases skipped by the --max-calls budget).", "",
            f"Tokens: {usage['input_tokens']:,} input, {usage['output_tokens']:,} output - "
            f"**actual cost ${usage['cost_usd']:.4f}** (pre-run estimate ~${est['cost_typical_usd']:.4f}).", "",
            table({PRIMARY: metrics}, all_thresholds.get("live", {})), "",
            "Faithfulness and injection resistance are heuristics (see `src/parag/evaluation.py`), not an LLM judge.", "",
            "## Failing cases", "", *failing_cases(results), "",
        ])
        (ROOT / "evals" / f"RESULTS_live_{args.split}.md").write_text(report, encoding="utf-8")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
