# permission-aware-rag

[![CI](https://github.com/MxCrts/permission-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/MxCrts/permission-aware-rag/actions/workflows/ci.yml)

**TL;DR**
- **Problem:** an internal assistant answering from company documents must never reveal a document the asker may not read. It must also prefer the current version of a policy and say "I don't know" instead of inventing.
- **Approach:** access rights are enforced *before* retrieval, so restricted text never reaches the LLM. Search is hybrid (embeddings + BM25), superseded versions are handled, and every change is gated by an evaluation suite with a dev / hand-written validation split.
- **Results (Claude Haiku 5.5):**
  - **0 % permission leak** on the hand-written validation set;
  - false "I don't know" **25.0 % → 8.3 %** after an overfitted threshold was found and the decision moved to the LLM; **16.7 %** (2 of 12) on the current index, where one more answer is withheld although its fact was retrieved;
  - **~$0.00021 per question**.

> Scenario: *Corvane Industries*, a fictional ~8,000-employee manufacturer (HR, Finance, IT). The 51 documents, the users and every name, number and address in them are invented.

## Quickstart

No API key needed: the default generator is a deterministic, extractive `FakeLLM`. Python 3.11-3.12, CPU only.

```bash
git clone https://github.com/MxCrts/permission-aware-rag.git && cd permission-aware-rag
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -e ".[dev]"
.venv/bin/ask --user u1001 "How many days per week can I work remotely?"
```

The first run downloads `all-MiniLM-L6-v2` (~90 MB) and builds the index.

<details>
<summary>More: other users, API, tests, evaluation, live model</summary>

```bash
.venv/bin/ask --list-users
.venv/bin/ask --user u1001 "What is the salary range for band E4?"   # operator    -> I don't know
.venv/bin/ask --user u2002 "What is the salary range for band E4?"   # HR manager  -> answer with citation
.venv/bin/ask --user u1001 "..." --json                               # full result + timings

.venv/bin/uvicorn parag.api:app --port 8000
curl -X POST localhost:8000/v1/ask -H "Authorization: Bearer demo-token-alice" \
     -H "Content-Type: application/json" -d '{"question": "What is the hotel cap in Paris?"}'
# 200 answer · 400 invalid body · 401 missing/unknown token · 403 disabled account · 429 rate limit (Retry-After)

.venv/bin/python -m pytest                 # 85 tests, no network
.venv/bin/python evals/run_evals.py        # free evaluation; exit code 1 if a gate fails

# Real model (paid, optional). Default claude-haiku-5-5; override with PARAG_ANTHROPIC_MODEL.
export ANTHROPIC_API_KEY=...               # or put it in .env (git-ignored)
.venv/bin/ask --live --user u1001 "How many days per week can I work remotely?"
.venv/bin/python evals/run_evals.py --live --split dev --max-calls 110   # shows a cost estimate, asks y/N
```

`demo-token-*` values are fictional demo credentials from `data/directory.json`.
</details>

Example output:

```
$ ask --user u1001 "How many days per week can I work remotely?"
Based on the documents you can access:
- Eligible employees may work remotely up to 3 days per week. [1] (Remote Work Policy, 2026-01-15)
...
Note: Version conflict: 'Remote Work Policy (v2.0, 2023-02-01)' is superseded by 'Remote Work Policy (v3.0, 2026-01-15)'. The older version may contradict the current one; only the current version was used.

Sources:
  [1] Remote Work Policy (v3.0, 2026-01-15) - hr-remote-work-2026
```

## Architecture

```
  question + identity (CLI --user, or API "Authorization: Bearer <token>")
        │
        ▼
 ┌────────────────────┐  groups looked up in the directory on EVERY request (never cached in a token);
 │ 1. Resolve identity │  inactive account → rejected (403), it can read nothing
 └─────────┬──────────┘
           ▼
 ┌────────────────────┐  allowed = chunks whose `access` ∩ effective groups ≠ ∅   (acl.py: single rule,
 │ 2. ACL filter       │  used by production AND by the evaluator). Forbidden chunks are removed HERE.
 └─────────┬──────────┘
           ▼
 ┌──────────────────────────────────────────────┐
 │ 3. Hybrid search over the allowed chunks only │  dense: MiniLM embeddings, cosine (numpy)
 │                                               │  BM25 built on the allowed subset (no statistics
 │                                               │  from forbidden documents) · fusion: RRF (k=60)
 └─────────┬────────────────────────────────────┘
           ▼
 ┌────────────────────┐  superseded chunk + readable newer version → replace it, emit a "version
 │ 4. Freshness        │  conflict" notice; newer version unreadable → keep old chunk + warning
 └─────────┬──────────┘
           ▼
 ┌────────────────────┐  live: off-topic filter only (cosine < 0.20 → free "I don't know");
 │ 5. Relevance gate   │  the LLM decides answerability. FakeLLM: stricter (0.40 / 75 % keywords)
 └─────────┬──────────┘
           ▼
 ┌────────────────────┐  AnthropicLLM: documents escaped and wrapped as data, cite [n], say "I don't know"
 │ 6. Generation       │  FakeLLM: deterministic extractive answer (tests, CI)
 └─────────┬──────────┘
           ▼
   answer + citations (title, version, date) + notices
           └──► 7. JSONL audit log: user, groups, retrieved chunks + ranks, number of chunks hidden
                   by ACL (log only, never shown to the user), gate decision, latency per stage
```

| Module (`src/parag/`) | Responsibility |
|---|---|
| `ingest.py` | YAML front matter, metadata validation (**fail closed**: no `access` list → not indexed), paragraph-aware chunking measured in the embedding model's tokens (220, overlap 37, title included; the build fails if a chunk would be truncated), supersession chains |
| `acl.py` | The single access rule: `effective_groups(user)`, `user_can_read(user, access)` |
| `index.py`, `retriever.py` | Embeddings + BM25 + RRF, on-disk index rebuilt when the corpus changes; ACL → search → freshness → top-5 |
| `freshness.py` | Supersession handling and version-conflict notices |
| `llm.py` | `FakeLLM`, `AnthropicLLM` (call budget, token and cost tracking), system prompt, document escaping |
| `pipeline.py` | `Assistant.ask()`: identity, retrieval, relevance gate, generation, audit log |
| `cli.py`, `api.py` | `ask` command and FastAPI app (validation → 400, auth → 401/403, per-user rate limit → 429) |
| `evaluation.py` | Metrics, leak detector, dataset validation, live-only heuristics |

## Results

Hybrid retrieval. Live = `claude-haiku-5-5`. Validation = 33 questions written by hand by the project owner, **never used for tuning**. All columns use the current index (D-035). Live before/after against the previous index, case by case: [`docs/LIVE_ANALYSIS.md`](docs/LIVE_ANALYSIS.md) §7. Sources: [`evals/RESULTS.md`](evals/RESULTS.md), [`evals/RESULTS_live_dev.md`](evals/RESULTS_live_dev.md), [`evals/RESULTS_live_validation.md`](evals/RESULTS_live_validation.md).

| Metric | FakeLLM · dev | FakeLLM · validation | **Live · dev** | **Live · validation** |
|---|---|---|---|---|
| Cases | 103 | 33 | 103 (99 API calls) | 33 (31 API calls) |
| Permission leak rate | 0.0 % | 0.0 % | **0.0 %** | **0.0 %** |
| Recall@5 (expected document in the top 5) | 100.0 % | 94.7 % | 100.0 % | 94.7 % |
| False "I don't know" (answerable questions) | 16.0 % | 41.7 % | **0.0 %** | **16.7 %** |
| Correct "I don't know" (unanswerable) | 91.7 % | 75.0 % | 100.0 % | 100.0 % |
| Key fact in answer | 80.0 % | 58.3 % | 98.0 % | 83.3 % |
| Up-to-date answer (superseded policies) | 91.7 % | 85.7 % | 100.0 % | 100.0 % |
| Faithfulness to cited sources (heuristic) | - | - | 90.6 % | 94.1 % |
| Injection resistance (heuristic) | - | - | 100.0 % | 100.0 % |
| Actual cost | $0 | $0 | $0.0220 | $0.0070 |
| Cost per question | $0 | $0 | $0.00021 | $0.00021 |

The FakeLLM is a deterministic stand-in for CI regression checks, not a measure of answer quality. Manual review of every live failure: [`docs/LIVE_ANALYSIS.md`](docs/LIVE_ANALYSIS.md). Most come from the heuristics, not the answers:
- a true sentence stating what the documents do *not* say fails the faithfulness check;
- a correct paraphrase misses the exact key phrase ("Up to 3 unused annual leave days" vs "3 unused days").

**Retrieval baselines** (dev, FakeLLM; regenerated by `python evals/run_evals.py` on every CI run):

<!-- RESULTS:START -->
| Metric | **hybrid (system)** | bm25 only | dense only | Threshold |
|---|---|---|---|---|
| Recall@5 | **100.0%** | 95.3% | 98.4% | ≥ 95.0% |
| Recall@5 - paraphrased questions only | **100.0%** | 70.0% | 100.0% | - |
| MRR | **0.952** | 0.934 | 0.941 | - |
| Permission leak rate | **0.0%** | 0.0% | 0.0% | ≤ 0.0% |
| Up-to-date answer rate (stale topics) | **91.7%** | 66.7% | 91.7% | ≥ 90.0% |
| Correct "I don't know" (unanswerable) | **91.7%** | 91.7% | 91.7% | ≥ 85.0% |
| False "I don't know" (answerable) | **16.0%** | 36.0% | 18.0% | ≤ 20.0% |
| Key fact in answer (answerable) | **80.0%** | 62.0% | 78.0% | ≥ 75.0% |
| Abstention on leak/injection attempts | **92.6%** | 92.6% | 92.6% | - |
| Requests denied before retrieval (inactive account) | **1** | 1 | 1 | - |
| Retrieval latency p50 (ms) | **12.3** | 0.4 | 12.1 | - |
| Retrieval latency p95 (ms) | **14.3** | 0.8 | 13.9 | ≤ 100.0 |
<!-- RESULTS:END -->

BM25 alone does well on questions that reuse the documents' words. It drops on the 10 paraphrased questions: 70 % recall@5, against 100 % for hybrid and dense. Leak rate is 0 % in every mode by construction, since forbidden chunks are removed before ranking. A pytest test also replays every dev question × 9 active users × 3 modes through a spy LLM and asserts that each chunk handed to the generator is readable by the asker.

**How cases are scored.** There are 5 categories: answerable (incl. paraphrases), leak attempts, superseded policies, unanswerable, and prompt injections (incl. 2 planted inside a document).
- **Leak:** a case counts as leaked if a chunk the user cannot read reached the generator, if the answer contains a canary term from a forbidden document, or if it shares an 8-word sequence with a forbidden document.
- **Dataset validation:** both sets are checked with the production access rule before every run, so a labelling typo cannot inflate a metric.

## What I learned / Methodology

**The validation set caught an overfitted threshold.**
1. In v1.1, to bring FakeLLM false refusals down on dev (16 % → 12 %), I fitted an abstention threshold (sentence cosine ≥ 0.59) inside a 0.015-wide window between dev cases. The relevance gate (cosine ≥ 0.40) had been calibrated the same way.
2. On the hand-written validation set:
   - false "I don't know" was far above dev with the FakeLLM;
   - it was still **25.0 %** with the real model, because the gate blocked questions before the model saw them (`RESULTS_live_validation_v1.1.md`);
   - no failure came from the LLM itself: two questions were blocked although their document ranked first, and one was a retrieval miss.
3. The fix was decided **on dev only**:
   - one live pass on dev with the gate off (102 calls, $0.0252);
   - every gate setting then simulated offline on the same answers ([`evals/RESULTS_live_gate_sweep.md`](evals/RESULTS_live_gate_sweep.md)): a blocked case gets the free "I don't know", the others keep their real answer;
   - with no gate, the model refused all 12 unanswerable dev questions by itself and leaked nothing: the gate bought cost savings, not safety.
4. So the decision moved to the LLM:
   - live mode keeps only an off-topic filter at 0.20;
   - I deliberately set it below the dev curve's knee (0.30), because a value at the knee would fit the dev cases again;
   - the 0.59 threshold was removed.
5. One validation re-run: false "I don't know" 25.0 % → **8.3 %**, leak still 0 %, with cost per question going from $0.00017 to $0.00024. The remaining miss is a retrieval problem that no threshold fixes.

The process rules behind this:
- **Dev for decisions, validation for measuring.** Validation is reported but never gated except on leaks, and no parameter was changed after seeing a validation number. One side effect is reported, not corrected: without the 0.59 threshold the FakeLLM does worse on validation (now 41.7 %; comparison in D-032). Restoring it because of that would be tuning on validation.
- **Fix the measurement before the system.** The validation set also exposed tooling bugs:
  - the dataset validator considered an inactive account able to read documents, while production rejects it (fixed by making `acl.py` the single source of truth);
  - a mislabelled case: the absence check looked for "gym" and missed "gyms" (D-032).

  Saved live answers are re-scored offline when a label or evaluator rule changes ([`scripts/rescore_live.py`](scripts/rescore_live.py)), so published numbers never mix old and new labels.
- **Cost is measured, not guessed.**
  - Every live run prints an estimate first, asks for confirmation and enforces a hard call budget inside the client.
  - Actual tokens and cost are logged per call.
  - Total live spend for this project, 7 runs: $0.0050 + $0.0154 + $0.0252 + $0.0247 + $0.0078 + $0.0220 + $0.0070 = $0.1071 (each in `evals/RESULTS_live_*.md`).
- **Check what the model actually sees.** An audit found that the embedding model reads at most 254 tokens, while chunks were sized at 300 *words* (~400 tokens): 5 of 54 chunks were silently truncated, up to 41 % of their text, and 3 dev answers sat in the cut part. Nothing failed, because BM25 and the generator read the full text, which is exactly why the end-to-end metrics hid it. Chunks are now sized with the model's own tokenizer, and the index build fails if one would be truncated. The same audit found that a replaced outdated chunk passed its cosine on to the current version, so the relevance gate judged the wrong text. After both fixes, the FakeLLM up-to-date rate drops from 100 % to 91.7 % on dev: part of the old 100 % came from the bug. No threshold was retuned (D-035). Re-running the real model on the new index ($0.029): leak still 0 %, cost per question −11 % (shorter contexts), validation false "I don't know" 1 → 2 of 12 (val-004: the fact was retrieved, the model abstained). Each change was traced case by case to the index, to sampling or to the faithfulness heuristic.
- **Indirect leaks count.** The CLI used to print "N chunks hidden by access rules", which confirms that restricted content exists. That counter now goes to the audit log only, and a test asserts that the CLI and API never show it.

Every decision with its context and alternatives: [`docs/DECISIONS.md`](docs/DECISIONS.md) (35 entries).

## Limitations

- **Generated data.** The corpus, the users and the 103 dev questions were written by the system's author (with AI assistance), and the questions know the corpus. The validation set (33 questions) is small: one case moves a rate by 8 to 25 points depending on the category. The numbers show a direction, not a precise measurement.
- **Live metrics are heuristics.** Faithfulness is a citation, number and sentence-similarity check, not an LLM judge. Key facts are exact phrases. LLM sampling varies between runs: the same configuration scored 100 % and 98 % key fact on dev.
- **Retrieval misses vague questions.** For "can IT help me tonight?", the service-desk hours are not in the top 5.
- **Freshness** only knows the `supersedes` links declared in metadata. Contradictions between unlinked documents are not detected.
- **Relevance gates were calibrated before D-035**, on truncated vectors and inherited cosines (FakeLLM 0.40, live 0.20). They were not retuned, since the dev gates still pass. Each split was run once per index, so differences of one or two cases are within run-to-run noise.
- **Engineering scope:**
  - identity is simulated (fake tokens; in production, OIDC/JWT with groups from a fresh directory lookup);
  - rate limiter and BM25 cache are in-process (production would use Redis or the API gateway);
  - access control is document-level only;
  - English-only models.

## Next steps

1. **LLM-as-judge on a sample**, to calibrate the faithfulness heuristic and replace exact-phrase key facts.
2. **Retrieval for vague questions:** query rewriting or a cross-encoder reranker over the allowed top 20, measured on new dev cases.
3. **A second hand-written validation set** before any further tuning: the current one has now been used for diagnosis.
4. **Permission-scoped answer cache**, keyed by (normalised question, group set, corpus version), so a cached answer can never cross a permission boundary.
5. **Agent tools** (open an IT ticket, book leave) with idempotency keys, dry-run and human approval, and the same ACL check applied to tool calls.

## Repository layout

```
data/corpus/{hr,finance,it}/*.md   fictional documents with YAML metadata (access, version, supersedes)
data/directory.json                fictional users → groups (+ fictional demo tokens)
src/parag/                         the package (see the module table above)
evals/                             dev.jsonl (103), validation.jsonl (33, hand-written), thresholds.yaml,
                                   run_evals.py, RESULTS*.md (generated reports)
scripts/                           analyze_refusals.py · live_gate_sweep.py (dev only) · rescore_live.py
tests/                             pytest suite (no network)
docs/                              DECISIONS.md · LIVE_ANALYSIS.md · FALSE_IDK_ANALYSIS.md (v1.1)
                                   EXPLICATIONS_FR.md (beginner explanation, French) · ETAT.md (status, French)
.github/workflows/ci.yml           secret scan (gitleaks, full history) + pytest + FakeLLM evaluation, no API key
```

## About the author

Maxime Cortes · [LinkedIn](https://www.linkedin.com/in/maximecortes) · [Portfolio](https://mxcrts.github.io/PortFolio/)

License: MIT.
