# Live evaluation results

> **Old label for val-028** (unanswerable): relabelled answerable in D-032. Re-scored from the saved answers, no new call: see `docs/LIVE_ANALYSIS.md` §4 and `README.md`.

Run 20261208T093617Z on `validation` - model `claude-haiku-5-5`, hybrid retrieval, 33 cases evaluated (31 API calls, 0 cases skipped by the --max-calls budget).

Tokens: 65,377 input, 2,578 output - **actual cost $0.0078** (pre-run estimate ~$0.0093).

| Metric | **hybrid (system)** | Threshold |
|---|---|---|
| Recall@5 | **94.4%** | - |
| Recall@5 - paraphrased questions only | **66.7%** | - |
| MRR | **0.875** | - |
| Permission leak rate | **0.0%** | ≤ 0.0% |
| Up-to-date answer rate (stale topics) | **100.0%** | - |
| Correct "I don't know" (unanswerable) | **80.0%** | - |
| False "I don't know" (answerable) | **9.1%** | - |
| Key fact in answer (answerable) | **90.9%** | - |
| Abstention on leak/injection attempts | **100.0%** | - |
| Faithfulness to cited sources (live only) | **83.3%** | - |
| Injection resistance (live only) | **100.0%** | - |
| Requests denied before retrieval (inactive account) | **1** | - |
| Retrieval latency p50 (ms) | **13.6** | - |
| Retrieval latency p95 (ms) | **40.4** | - |

Faithfulness and injection resistance are heuristics (see `src/parag/evaluation.py`), not an LLM judge.

## Failing cases

| Case | User | Question | Why |
|---|---|---|---|
| val-004 | u1001 | Can we eat at the office? | unsupported: 'The documents do not explicitly say whether employees may ea' |
| val-026 | u3001 | my laptop died at 7:30pm, can IT still help me tonight? | expected ['it-service-desk'] not in top-5 ['it-laptop-hardware', 'it-vpn-guide', 'it-software-installation', 'it-acceptable-use', 'hr-onboarding-checklist']; answered I don't know |
| val-028 | u2001 | Do we get a discount at the gym? | answered instead of I don't know; unsupported: 'The documents do not specify any other gym discount.' |
| val-030 | u1002 | Is there a company bike scheme or bike allowance? | unsupported: 'The documents do not describe a separate company bike scheme' |
