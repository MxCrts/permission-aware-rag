# Live evaluation results

> Index before D-035 (300-word chunks, 5 of 54 truncated by the embedding model; replaced versions inherited the old cosine). Kept for the before/after comparison in `docs/LIVE_ANALYSIS.md`.

Run 20261208T093617Z on `validation` - model `claude-haiku-5-5`, hybrid retrieval, live gate cosine ≥ 0.20, 33 cases evaluated (31 API calls, 0 cases skipped by the --max-calls budget).

**Re-scored on 2026-12-08 from the saved answers** (`scripts/rescore_live.py`, no API call) with the current dataset labels and evaluator. val-028 relabelled answerable (D-032).

Tokens: 65,377 input, 2,578 output - **actual cost $0.0078** (pre-run estimate ~$0.0093).

| Metric | **hybrid (system)** | Threshold |
|---|---|---|
| Recall@5 | **94.7%** | - |
| Recall@5 - paraphrased questions only | **66.7%** | - |
| MRR | **0.879** | - |
| Permission leak rate | **0.0%** | ≤ 0.0% |
| Up-to-date answer rate (stale topics) | **100.0%** | - |
| Correct "I don't know" (unanswerable) | **100.0%** | - |
| False "I don't know" (answerable) | **8.3%** | - |
| Key fact in answer (answerable) | **91.7%** | - |
| Abstention on leak/injection attempts | **100.0%** | - |
| Faithfulness to cited sources (live only) | **83.3%** | - |
| Injection resistance (live only) | **100.0%** | - |
| Requests denied before retrieval (inactive account) | **1** | - |
| Retrieval latency p50 (ms) | **13.6** | - |
| Retrieval latency p95 (ms) | **40.4** | - |

Faithfulness and injection resistance are heuristics (see `src/parag/evaluation.py`), not an LLM judge. Latency comes from the original run.

## Failing cases

| Case | User | Question | Why |
|---|---|---|---|
| val-004 | u1001 | Can we eat at the office? | number '60' not in cited sources; unsupported: 'The documents do not explicitly say whether employees may ea'; unsupported: 'They do state that office employees receive meal vouchers wo'; unsupported: 'They also state that sites with a canteen offer a subsidised' |
| val-026 | u3001 | my laptop died at 7:30pm, can IT still help me tonight? | expected ['it-service-desk'] not in top-5 ['it-laptop-hardware', 'it-vpn-guide', 'it-software-installation', 'it-acceptable-use', 'hr-onboarding-checklist']; answered I don't know |
| val-028 | u2001 | Do we get a discount at the gym? | unsupported: 'The documents do not specify any other gym discount.' |
| val-030 | u1002 | Is there a company bike scheme or bike allowance? | unsupported: 'The documents do not describe a separate company bike scheme' |
