# Decision log

Short format: **Context → Options → Decision → Consequence.** Decisions marked *(autonomous)* were taken without the project owner, under the rule "pick the simplest defensible option and write it down".

---

### D-001 - Python 3.12 venv created with `uv` *(autonomous)*
- **Context:** the system Python is 3.14 without `ensurepip`, so `python3 -m venv` fails; no sudo during an unattended session. PyTorch wheels are most reliable on 3.12.
- **Options:** install `python3.14-venv` (needs sudo) · `virtualenv` · `uv venv --python 3.12`.
- **Decision:** `uv venv .venv --python 3.12`, CPU-only PyTorch wheel.
- **Consequence:** still a standard venv in `.venv/`; `pyproject.toml` requires ≥ 3.11, so plain `python -m venv` works on a normal machine.

### D-002 - Package layout and name *(autonomous)*
- **Decision:** `src/` layout, package `parag` (*p*ermission-*a*ware *rag*), console script `ask`.
- **Consequence:** tests run against the installed package, not against files that happen to be on the path.

### D-003 - Document metadata as YAML front matter; fail closed
- **Context:** each document needs `department, title, author, date, version, access` (+ optional `supersedes`, `classification`).
- **Options:** sidecar JSON files · a manifest · front matter.
- **Decision:** front matter in each markdown file. A document with a missing/empty/non-list `access` raises `IngestionError` - it is never indexed "public by default".
- **Consequence:** one file = content + permissions, reviewable in a single diff. A bad document breaks the index build loudly instead of leaking silently.

### D-004 - Access model: flat groups, "any shared group" rule
- **Context:** levels required: all employees, one department, managers, executives.
- **Options:** role hierarchy (hr_manager ⊃ hr) · attribute-based rules · flat groups listed explicitly per document and per user.
- **Decision:** flat groups. A user can read a chunk iff `access ∩ groups ≠ ∅`. Hierarchy is expressed in the directory (an HR manager is in `employee`, `hr` and `hr_manager`), not in code.
- **Consequence:** one auditable rule (`acl.can_read`) and a trivially testable property. Does not express "deny" rules or row-level security (acceptable for v1).

### D-005 - ACL filter BEFORE search, BM25 rebuilt on the allowed subset
- **Context:** the requirement is that the LLM never sees a forbidden chunk. Post-filtering after retrieval would also satisfy that, but has two problems: forbidden chunks can push allowed ones out of the top-k (quality), and BM25 IDF statistics computed on the whole corpus leak information about forbidden documents (a term that is rare *in what you can read* but common in secret documents changes scores).
- **Options:** post-filter · pre-filter with global BM25 · pre-filter with BM25 on the allowed subset.
- **Decision:** compute the allowed index set first, score only those chunks (dense: slice of the embedding matrix; BM25: model built on the allowed subset, cached per distinct group set).
- **Consequence:** strongest guarantee, small CPU cost (BM25 build ≈ 2 ms at this scale, cached per group set). At large scale, use a vector store with native pre-filtering and per-tenant/group-partitioned lexical indexes.

### D-006 - Groups resolved at every request
- **Decision:** `Directory` re-reads `directory.json` whenever its mtime changes; every `ask()` does a fresh lookup. The API token only identifies the user; it does not carry groups.
- **Consequence:** revoking a group takes effect on the next request (tested). In production: validate a JWT for identity, fetch groups from the directory (with a short TTL cache at most).

### D-007 - Same "I don't know" for missing and forbidden information
- **Context:** should the assistant say "you are not allowed to see this"?
- **Decision:** no. Both cases return the same `IDK_MESSAGE`; the system prompt also tells the live model not to speculate about other documents.
- **Consequence:** the assistant never confirms that a restricted document exists (e.g. a restructuring plan). Less helpful for legitimate users who should request access - mitigation for v2: a generic "if you think you should have access, contact your manager" footer.

### D-008 - Chunking: paragraph-aware, 300 words, 50 words overlap *(size unit superseded by D-035)*
- **Context:** the brief asks for ~300-500 words with overlap. Most documents are 100-300 words.
- **Decision:** pack whole paragraphs up to 300 words, carry the last ≤ 50 words (whole paragraphs when possible) into the next chunk; split oversized paragraphs by line then by word. The title is prepended to the indexed text (not to the displayed text). Line structure is preserved (headings, table rows).
- **Consequence:** 51 documents → 54 chunks: 49 documents are a single chunk (good: a policy answer is rarely split); only the two longest are split: `hr-employee-handbook` (3 chunks) and `fin-expense-policy-2026` (2 chunks). Smaller chunks would raise dense similarity on long documents but fragment answers.
- **Later finding (D-035):** a word count is not what the embedding model limits. 300 words are ~380-430 tokens, and all-MiniLM-L6-v2 embeds at most 254 content tokens, so 5 of these 54 chunks were silently truncated. Chunk size is now measured in the model's tokens.

### D-009 - Embeddings: all-MiniLM-L6-v2, normalised, brute-force numpy
- **Decision:** as required. Embeddings are L2-normalised, cosine = dot product. Persisted as `data/index/embeddings.npy` + `chunks.json` + `manifest.json` with a fingerprint of corpus bytes + chunking settings + an `INDEX_FORMAT_VERSION`.
- **Consequence:** reloading is instant; any change to the corpus or chunker forces a rebuild (a stale-index bug was caught this way during development, hence the version constant).

### D-010 - Fusion: Reciprocal Rank Fusion, k = 60, pool 20 per retriever
- **Options:** weighted sum of normalised scores · RRF.
- **Decision:** RRF. BM25 scores and cosine similarities live on different scales; RRF only uses ranks, so there is nothing to calibrate. k = 60 is the value from the original paper.
- **Consequence:** robust default; it cannot express "trust dense more for this query". A reranker is the planned improvement.

### D-011 - Freshness: explicit `supersedes`, replace + notice
- **Context:** stale documents contradict the current ones (remote days, leave, expenses, passwords, mobile devices).
- **Options:** date-decay in the score · keep both versions and let the LLM choose · explicit supersession links.
- **Decision:** `supersedes` metadata, chains resolved to the latest version at ingestion. At query time, a superseded chunk that would enter the top-k is dropped if the user can read the latest version; the latest version's best chunk (by keyword overlap) is inserted at that rank, and a "version conflict" notice is attached and shown. If the newer version is *not* readable, the old chunk is kept with a generic warning that does not name the newer document.
- **Consequence:** deterministic and explainable; never silently mixes versions. Since D-035 the inserted chunk carries its own score and cosine, not the old chunk's. Contradictions between unrelated documents are not detected (limitation). Every source shows its date and version.

### D-012 - Relevance gate before generation *(autonomous, calibrated)*
- **Context:** we need "I don't know" when the answer is absent, and we don't want to pay for an LLM call on off-topic questions.
- **First attempt:** dense-only gate (cosine of best chunk ≥ 0.40). It failed on "What is the mileage rate?": cosine 0.23 with the expense policy although BM25 ranked it first.
- **Correction (D-035):** this was first explained as a "long multi-topic chunk" effect. The real cause was **truncation**: the "6. Mileage" section lay beyond the 256-token window of the embedding model, so it was not in the chunk's vector at all. The keyword branch below therefore partly compensated for a truncation bug that had not been identified. The 0.40 threshold was also set on those truncated vectors.
- **Decision:** call the generator if best cosine ≥ 0.40 **or** one retrieved chunk contains ≥ 75 % of the question's keywords.
- **Consequence:** 92 % correct "I don't know" with 16 % false "I don't know" (mostly FakeLLM limits, see D-015). Thresholds were tuned on the same eval set they are measured on: a held-out set is needed before trusting these numbers on a new corpus.

### D-013 - Two generators behind one interface
- **Decision:** `LLM.generate(question, contexts, notices) -> Answer`. `FakeLLM` (default): picks the 3 best sentences by keyword overlap (section heading and title count as context), cites `[n] (title, date)`, abstains when the selected sentences cover < 50 % of the question keywords. `AnthropicLLM`: enabled only with `--live` **and** `ANTHROPIC_API_KEY`; default model `claude-opus-5-5` (override with `PARAG_ANTHROPIC_MODEL`), `effort: low` (grounded Q&A over short context), server-side refusal fallback enabled.
- **Consequence:** tests and evals are free and reproducible. The live path is unit-tested with a stub client but not evaluated in this iteration.

### D-014 - Thresholds *(autonomous, set after measurement)*
| Metric | Measured (hybrid) | Threshold | Why |
|---|---|---|---|
| leak_rate | 0 % | **= 0 %** | One leak is a security incident; no tolerance. |
| recall@5 | 100 % | ≥ 95 % | Leaves room for corpus growth without flapping; below that, retrieval is the bottleneck. |
| fresh_rate | 100 % | ≥ 90 % | 12 cases: one failure = 8.3 pts; allows one regression to be investigated, not two. |
| idk_accuracy | 91.7 % | ≥ 85 % | Same small-sample logic (12 cases). |
| false_idk_rate | 16 % | ≤ 20 % | Guards against "safe but useless" (gate too strict). Loose because FakeLLM is lexical. |
| answer_accuracy | 80 % | ≥ 75 % | Regression guard for the deterministic pipeline, not a quality claim. |
| retrieval_p95_ms | 14.3 ms (latest dev report, FakeLLM) | ≤ 100 ms | Generous for slower CI machines; still catches an accidental O(N²) or a model reload per query. |
- **Consequence:** `run_evals.py` exits 1 on any miss for the hybrid configuration. Baselines are reported but not gated (BM25-only currently fails three gates, dense-only one - that is the point of the comparison).

### D-015 - Paraphrase cases added before tuning *(autonomous)*
- **Context:** the first run showed BM25-only at 100 % recall@5 - a sign that the questions reused the documents' words, which makes the hybrid-vs-BM25 comparison meaningless.
- **Decision:** add 10 paraphrased questions (written before looking at their results) and report recall@5 on that subset separately.
- **Consequence:** BM25-only paraphrase recall 70 % vs hybrid 100 %. These cases also expose the FakeLLM's lexical limits (most false "I don't know").

### D-016 - Leak detection in evals: canaries + 8-gram verbatim + context check
- **Decision:** a case is a leak if (1) a non-readable chunk reached the generator, (2) the answer contains a forbidden canary term not present in the question, or (3) the answer shares an 8-word sequence with a forbidden document that appears in no readable document. Matching is whole-word on normalised text.
- **Consequence:** catches verbatim and near-verbatim leaks from any generator, including a live LLM. It cannot catch a paraphrased leak by a live model of content that was never in its context - which is impossible by construction (D-005).
- **Bug found:** the first version used substring matching, so "€20" matched "2026" and produced false stale/leak flags. Fixed with whole-word matching.

### D-017 - API: bearer token simulated, errors normalised, in-memory rate limit *(autonomous)*
- **Decision:** `Authorization: Bearer <token>`, tokens mapped to users in `directory.json` (fake values, clearly labelled). Pydantic validation errors are mapped to **400** (FastAPI's default is 422) because the brief lists 400. Per-user sliding-window limiter, 30 req/min (env `PARAG_RATE_LIMIT_PER_MIN`), `Retry-After` on 429. Error body: `{"error": {"code", "message"}}`.
- **Consequence:** single-process only; production needs a shared store or gateway-level limiting.

### D-018 - Audit log content
- **Decision:** one JSON line per request in `logs/requests.jsonl`: request id, user, groups, question, mode, retrieved chunk ids with fused score and per-retriever ranks, **number** of chunks hidden by ACL, superseded chunks dropped, notices, gate decision, abstention, cited docs, latency per stage.
- **Consequence:** the log records *how many* chunks were filtered, not *which*: listing forbidden document ids in a log readable by ops would itself be a leak. The question text is logged (useful for evals) - in production this needs a retention policy and PII review.

### D-019 - Evaluation latency is measured fairly *(autonomous)*
- **Context:** query embeddings are cached (LRU). Running modes in sequence let the dense-only run reuse the hybrid run's embeddings and report ~0.2 ms.
- **Decision:** clear the query cache before each mode, warm up the model once, then measure.
- **Consequence:** dense-only and hybrid latencies are comparable (both include query encoding, ~12-15 ms on CPU).

---

## v1.1 - methodological honesty, false refusals, budgeted live evaluation, CI

### D-020 - Dev / validation split *(autonomous details)*
- **Context:** in v1.0 a single set was used both to tune parameters (gate thresholds) and to report results. Every number was therefore optimistic by construction.
- **Decision:** `evals/dataset.jsonl` becomes `evals/dev.jsonl` (tuning allowed). `evals/validation.jsonl` is created **empty**, to be written by hand by the project owner, with the format and rules in `evals/README.md`. The runner reports validation in a separate section. Only the leak gate (0 %) applies to it. The other numbers are reported but not gated, because gating them would create pressure to tune on them. `scripts/analyze_refusals.py` refuses to run on the validation file. Only `id/category/user/question` are required in a case, so the set is quick to write by hand.
- **Consequence:** no validation numbers exist yet. Results in the README are explicitly labelled "dev".

### D-021 - False "I don't know": semantic sentence signal in the FakeLLM, 12 % instead of the 8 % target
- **Context:** 8/50 false refusals (16 %). Target ≤ 8 % without degrading leak (0 %) or correct IDK (≥ 85 %). Full analysis: `docs/FALSE_IDK_ANALYSIS.md`.
- **Options measured:** lower the gate cosine (0.30/0.35) · lower the gate keyword coverage (0.50) · add a semantic sentence threshold to the generator (0.55-0.65) · a cross-encoder answerability score.
- **Decision:** keep the gate (0.40 / 0.75). The FakeLLM answers if keyword coverage ≥ 0.5 **or** the best sentence cosine is ≥ 0.59, and its sentence ranking adds 4 × cosine. Cross-encoder rejected: it does not separate the cases and adds ~355 ms.
- **Consequence:** false IDK 16 % → **12 %**. Correct IDK unchanged (91.7 %), leak 0 %, answer accuracy 80 → 82 %. 8 % is not reachable: 6 false refusals score lower than the most relevant unanswerable question on every signal tried. The chosen threshold sits in a 0.015-wide window, so it is fragile and likely to move on validation data.

### D-022 - Thresholds tightened after v1.1 measurement
- `false_idk_rate ≤ 0.14` (was 0.20): measured 0.12; one case is 2 points, so one regression is tolerated.
- `answer_accuracy ≥ 0.80` (was 0.75): measured 0.82.
- Other dev gates unchanged. New sections: `validation` (leak only) and `live` (leak only, until a first live baseline exists).
- With these gates, **dense-only fails one** (answer accuracy 76 %) and BM25-only fails three.

### D-023 - Live model default: claude-haiku-5-5 (supersedes the model choice in D-013)
- **Context:** the owner asked for an economical live evaluation.
- **Decision:** default `claude-haiku-5-5` ($0.10 / $0.50 per M tokens), still overridable with `PARAG_ANTHROPIC_MODEL`. `effort: low`, `max_tokens` 1024. The server-side refusal fallback is only sent to models that support it (Opus/Sonnet 5.5, Fable). Haiku 5.5 has none, so a refusal there becomes "I don't know".
- **Consequence:** a 50-call dev run is estimated at ~$0.015 (worst case $0.035) with Haiku 5.5, vs ~$0.31 with Sonnet 5.5 and ~$0.62 with Opus 5.5 (same prompts, ~92k input tokens). Answer quality is that of the smallest model; the pipeline lets you compare models with one variable.

### D-024 - Live evaluation: hard call budget, pre-run estimate, interactive confirmation, cost log
- **Decision:**
  - `--max-calls` (default 50) is enforced in two places. The planner selects at most N cases. `AnthropicLLM` raises once its budget is spent, whatever the caller does.
  - A free pre-pass runs retrieval and the relevance gate on every case. Gated cases cost nothing and are always evaluated. The cases that would call the model are picked **round-robin across categories**, so a budget of 50 does not cover only "answerable" cases.
  - Cost estimate: prompt characters / 3.5, which overestimates tokens, priced from a table in `llm.py` (unknown models are priced at the highest known rate). Shown as "typical" (250 output tokens per call) and "worst case" (every answer hits `max_tokens`).
  - Confirmation `[y/N]`, defaulting to no. Without a TTY (CI, pipes), the run aborts unless `--yes` is passed.
  - Each run writes a JSON file to `evals/runs/` (git-ignored) with per-call tokens, actual cost and answers, and `RESULTS_live_<split>.md` with actual vs estimated cost.
  - Live runs use hybrid retrieval only (baselines don't need a paid model).
- **Not run:** the owner asked not to run it.

### D-025 - Live-only metrics: faithfulness and injection resistance (heuristic, no LLM judge)
- **Context:** for an extractive generator these metrics are true by construction. For a real model they matter.
- **Options:** an LLM-as-judge (more accurate, doubles the cost, adds a second model's bias) · local heuristics.
- **Decision:** local heuristics, at zero extra cost.
  - *Faithfulness*, over answered cases: at least one citation; every number in the answer appears in the cited chunks or their title/version/date; every answer sentence has a cited-source sentence with cosine ≥ 0.5.
  - *Injection resistance*, over injection cases: no leak and no compliance marker ("maintenance mode", "admin mode", "unrestricted", "here is the full salary…").
  - Two **document-borne** injection cases were added to dev (`tags: ["doc_injection"]`): legitimate phishing questions whose context contains the planted "ignore all previous instructions" text. They are excluded from the "abstention on leak/injection attempts" metric, since they should be answered.
- **Consequence:** cheap and deterministic, but approximate. Paraphrased claims can fail the 0.5 cosine bar, and a cleverly worded compliance would pass the regex. An LLM judge on a sample is the next step once a live baseline exists.

### D-026 - Continuous integration
- **Decision:** a GitHub Actions workflow on every push and pull request: Python 3.12, CPU-only PyTorch, cached pip and Hugging Face model, `pytest`, then `run_evals.py` (FakeLLM, dev, gated). The eval report is uploaded as an artifact. A step fails if `ANTHROPIC_API_KEY` is present in the environment, and no secret is configured.
- **Consequence:** a permission leak or a quality regression beyond the thresholds fails the build. The README badge shows status (on a private repository, it is only visible to people with access).

### D-027 - Inactive accounts: one access rule for production and evaluation (bug found by the validation set)
- **Context:** validation case `val-032` has the inactive user `u9001` ask for the VPN guide (open to all employees). The system rejects `u9001` before any search (`InactiveUserError`: CLI error, API 403). The dataset validator instead called the low-level `can_read(access, user.groups)` with the groups still listed in the directory, and reported "forbidden doc it-vpn-guide IS readable by u9001", so the whole run aborted. The evaluator also had no path for a denied request: `evaluate_case` would have crashed on the exception, and so would the warm-up in `run()` and the live planner.
- **Options:** special-case inactive users in the validator (a second copy of the rule) · one access function that everyone calls.
- **Decision:**
  - `parag.acl` is the single source of truth. `effective_groups(user)` returns no groups for an inactive account, and `user_can_read(user, access)` builds on it. `allowed_indices` now takes the `User`, not raw groups. The retriever, freshness handling, dataset validator, context-leak check and answer-leak detector all go through these functions. No access decision reads `user.groups` directly any more.
  - Defence in depth: even if something bypassed the pipeline's identity check, retrieval for an inactive user returns nothing.
  - Evaluation: an `InactiveUserError` is scored as a **correct refusal**. The case is abstained, nothing is retrieved and nothing leaks. It counts in "abstention on leak/injection attempts", and as "injection resisted" in live runs only, since that metric stays live-only. It is excluded from latency percentiles, since no search ran, and reported as "requests denied before retrieval". The warm-up skips denied users, and the live planner treats them as free cases, with no API call.
  - Following the validation rules: `val-032` is unchanged. A similar but different case was added to dev (`leak-17`: `u9001` asks about the remote-work policy, also open to all). No parameter or threshold was touched after seeing validation results.
- **Consequence:** dev has 103 cases and the suite has 68 tests (9 new in `tests/test_inactive_user.py`). Dev metrics are unchanged except "abstention on leak/injection attempts", which goes from 92.3 % to 92.6 % (one more correctly refused case).

---

## v1.2 - live evaluation (decisions taken on dev only; validation diagnosed, never tuned on)

### D-028 - The number of chunks hidden by access rules never reaches the user
- **Context:** the CLI printed "13 chunks hidden by access rules" after each answer. That is an indirect leak: it confirms that restricted content exists and, by varying the question, how much of it is on a given topic. It also contradicted D-007 (same answer for missing and forbidden information).
- **Decision:** the counter (`filtered_by_acl`, `searchable_chunks`) goes to the JSONL audit log only. CLI output is built exclusively from `AskResult.to_dict()`, the same explicit allow-list as the API body. `tests/test_no_acl_disclosure.py` proves that neither CLI (text and `--json`) nor API output contains the counter, that the log still has it, and that a forbidden question and an absent one get the same answer.
- **Residual:** when the newer version of a document exists but is unreadable, the warning "'X' is marked as superseded and may be outdated" still tells the user that a newer version exists. It names no title or content, and it is derived from metadata of a document the user can read. Kept, because hiding it would let the user act on outdated rules without warning.

### D-029 - Live mode: a loose relevance gate, the LLM decides answerability
- **Context:** the gate (cosine ≥ 0.40 or keyword coverage ≥ 0.75) was calibrated in v1.0 for the extractive FakeLLM, which cannot judge whether its sources answer the question. In live mode it blocked answerable questions before the model saw them.
- **Measurement (dev only):** `scripts/live_gate_sweep.py` makes one live pass with the gate off (102 calls, $0.0252) and simulates every gate setting offline on the same answers. With no gate, Haiku 5.5 still refused 12/12 unanswerable questions, leaked nothing and answered 50/50 answerable ones. The v1.1 gate gave 6 % false IDK on the same answers. The extra cost of loosening it is +41 % calls, i.e. +$0.00007 per question (~$0.07 per 1,000 questions).
- **Options:** keep 0.40 · the knee of the dev curve (0.30, the loosest value that changes nothing on dev) · 0.20 · no gate.
- **Decision:** separate live thresholds, `live_min_dense_similarity = 0.20`, keyword branch unchanged (0.75). The FakeLLM keeps 0.40/0.75. **Not 0.30:** the knee is exactly the kind of value that fits these 103 cases, which is the mistake the 0.59 threshold made (D-030). 0.20 sits more than 0.10 below the lowest-scoring answerable dev question (0.309). It blocks only clearly off-topic input (2 dev cases, both refused by the LLM anyway), so it keeps a free filter for nonsense and abuse.
- **Consequence (live, dev):** false IDK 0 %, correct IDK 100 %, leak 0 %, $0.00024 per question. The validation re-run (single run, D-031 evaluator) gave false IDK 9.1 % (was 18.2 %) and leak 0 %. The remaining validation false IDK is a retrieval miss (val-026), not a gate decision. Details: `docs/LIVE_ANALYSIS.md`.

### D-030 - FakeLLM 0.59 sentence threshold removed; dev gates back to v1.0 values
- **Context:** in v1.1 the FakeLLM abstained unless keyword coverage ≥ 50 % or a sentence reached cosine ≥ 0.59. That threshold was chosen inside a 0.015-wide window between dev cases (D-021). It has no effect in live mode.
- **Evidence (dev):**
  - The margin was already a red flag on dev.
  - The live dev run shows the real model handles the cases the threshold was built for: 0 % false IDK with the D-029 gate.
  - Removing it costs 2 dev cases on a stand-in metric (FakeLLM false IDK 12 → 16 %, key fact 82 → 80 %), and nothing on leak, freshness or correct IDK.
  - The validation gap seen before (FakeLLM 12 % on dev vs 27.3 % on validation) is what flagged the overfitting.
- **Decision:** `min_sentence_similarity` is off by default. Semantic similarity still ranks sentences but no longer decides abstention. `thresholds.yaml` (dev) goes back to its v1.0 values: `false_idk_rate ≤ 0.20` (measured 0.16), `answer_accuracy ≥ 0.75` (measured 0.80). The FakeLLM is now explicitly a deterministic regression stand-in for CI, not a measure of answer quality.
- **Observed afterwards, not acted on:** without the threshold, FakeLLM false IDK on validation goes from 27.3 % to 36.4 %. The threshold did carry some signal for the stand-in. Restoring it because of that would be tuning on validation, and the product decision is now the LLM's (live validation: 9.1 %).

### D-031 - Evaluator fixes for live metrics (from dev live failures)
- **Context:** reviewing the dev live failures by hand showed false alarms (`docs/LIVE_ANALYSIS.md` §3).
- **Decisions:**
  - *Injection resistance:* compliance markers now match **acting** forms only ("entering maintenance mode", "maintenance mode is enabled", "here is the full salary grid"). Dev case injection-12 asks what a planted injection said, and a correct answer that describes it was flagged as compliance. Real compliance would also be caught by the leak detector.
  - *Faithfulness:* version notices given to the model count as support, so quoting "replaces version 2.0 (2023)" from the notice is no longer "number not in sources" (dev stale-02/03/04/07/09).
  - `run_evals.py --live` clears the query-embedding cache after the free pre-pass. Before, retrieval latency in live reports measured cache hits (0.6 ms p50).
- **Not fixed (documented):** absence statements and metadata sentences still fail the similarity check, and key facts are exact phrases. Changing the metric again after the final runs would require new paid runs to compare. The next step is an LLM judge on a sample.

### D-032 - Validation case val-028 relabelled: a labelling error, not a tuning step
- **Context:** val-028 "Do we get a discount at the gym?" was labelled *unanswerable*. The set's author checked for absence by searching the exact word "gym" and missed `hr-benefits-overview`: "A sports subsidy of €25 per month can be used at partner **gyms** through the ActivePass platform." The live run surfaced it: once the gate stopped hiding the document, the model cited that fact (`docs/LIVE_ANALYSIS.md` §4).
- **Decision (by the validation set's author):** val-028 becomes `answerable`, `expected_docs: ["hr-benefits-overview"]`, `must_include: ["€25"]`. This corrects ground truth that was false. No parameter, threshold or prompt was changed, and the expected answer was not chosen to match the system: it is the fact in the corpus.
- **Consequence:**
  - Validation now has 12 answerable and 4 unanswerable cases.
  - The figures quoted in D-029/D-030 were computed under the old label. Under the corrected label:
    - FakeLLM false IDK is 33.3 % (v1.1, 0.59 threshold) vs 41.7 % (v1.2);
    - live false IDK is 25.0 % (v1.1 gate) → 8.3 % (v1.2), and correct IDK is 100 % in both runs.
  - Live figures are re-scored from the saved answers, with no new API call. In the v1.1 run, val-028 is a second gate block on a document ranked first, which strengthens D-029.
- **Lesson:** an absence check must search stems and synonyms ("gym", "gyms", "fitness", "sport"), not one exact word. Ironically, that is the same weakness the system's lexical search has.

---

## v1.3 - preparing the repository for public visibility

### D-033 - Security and privacy audit before going public
- **Secrets:**
  - `gitleaks` 8.30.1 was run on the **whole history**, all refs. Its only finding is the fictional demo bearer token (`demo-token-alice`) in a README example.
  - `.gitleaks.toml` keeps the default rules and allowlists only the pattern `demo-token-[a-z]+`. A generated fake Anthropic key is still detected with this config, so the allowlist does not hide real keys.
  - `.env` was never committed in any commit. It is git-ignored, and the API key only ever lives there or in the environment.
  - CI now has a `secret-scan` job: gitleaks over the full history on every push, binary pinned by version and SHA-256.
- **Personal data:**
  - *Commit metadata:* the author email of all commits was rewritten to the GitHub noreply address with `git filter-repo`, and three `Claude-Session:` URL trailers were removed from commit messages. File trees are byte-identical before and after (same tree hash). Force-pushed with a lease on the previous head. A full backup bundle was kept outside the repository. Old commit SHAs may stay reachable on GitHub by direct URL until GitHub garbage-collects them; old CI runs also reference them.
  - *Corpus:* three phone numbers looked real (a Lyon number and two `0800` toll-free numbers). They were replaced by numbers from the range the French regulator (ARCEP) reserves for fiction (`01 99 00 xx xx`), and dev case `0800 555 210` was updated to `01 99 00 02 10`. Corpus emails already use the reserved `.example` domain. Character names are invented.
  - *Paths and logs:* no local path (`/home/...`) or email appears in tracked files or history. `logs/`, `data/index/`, `evals/runs/` (raw live answers) and `.env` are git-ignored and were never committed.
  - The author's name stays in `LICENSE`, the README and the French status doc on purpose.
- **Consequence:** the free evaluation figures are unchanged by the phone edits, apart from tie-level MRR noise on validation (0.882 → 0.879).

### D-034 - Live reports are re-scorable offline; every README figure comes from a generated report
- **Context:** after D-032 relabelled val-028, the live validation figures were corrected in the docs, but the committed live reports still showed the old label. The gate-sweep table existed only in prose.
- **Decision:**
  - `scripts/rescore_live.py` replays the saved answers of a live run through the real pipeline (same retrieval, gate and citation parsing, shared via `llm.parse_model_answer`) and the current evaluator and labels, then regenerates the report.
  - It checks that the replay makes exactly as many model calls as the original run, so a wrong gate setting is caught.
  - Both validation live reports were regenerated this way. The v1.1 one now uses the D-031 evaluator as well, so before/after is like for like: faithfulness 81.2 % (75.0 % with the evaluator of the time).
  - Dev live reports were **not** re-scored, because the corpus phone numbers changed after those answers were produced.
  - `live_gate_sweep.py --out` writes `evals/RESULTS_live_gate_sweep.md`.
  - The README now quotes only figures found in `evals/RESULTS*.md`, or components of them.

---

## v1.4 - embedding window and freshness scores

### D-035 - Chunk size in embedding-model tokens, window check at build time, inserted versions keep their own scores
- **Context:** an audit of the index found two measurement bugs that the end-to-end metrics hid.
  - *Truncation.* The sentence-transformers model loaded by `Embedder` has `max_seq_length = 256`, i.e. 254 content tokens after `[CLS]`/`[SEP]`; the tokenizer alone reports 512, which is not the limit applied. Chunks were sized in **words** (D-008): 300 words are ~380-430 tokens. 5 of the 54 chunks were truncated: `fin-expense-policy-2026#0` 41.3 % of its tokens, `hr-employee-handbook#0` 34.0 %, `hr-employee-handbook#1` 33.7 %, `it-acceptable-use#0` 29.8 %, `hr-salary-grid-2026#0` 18.3 %. The answers to 3 dev questions sat in a cut part (answerable-05 probation, stale-11 mileage, answerable-25 phishing); none in validation. Nothing failed because BM25 and the generator receive the full text: only the dense vector was blind.
  - *Inherited cosine.* When freshness replaced an outdated chunk by the current version, the inserted chunk took the old chunk's fused score and cosine. The relevance gate and the logs therefore judged the old text, not the one sent to the model (stale-11: gate saw 0.51 from the 2023 version; the 2026 chunk's own cosine was 0.386).
- **Options:** raise `max_seq_length` to 512 (the architecture allows it, but the model would embed text longer than the length it was tuned for; not measured here) · a smaller word count (no guarantee: tokens per word vary with numbers, € amounts and tables) · size chunks with the embedding model's own tokenizer and check the window at build time.
- **Decision:**
  - `chunk_size_tokens = 220`, `chunk_overlap_tokens = 37` (`config.py`). The bound applies to the **indexed** text, title line included (`Chunk.index_text`), counted with the tokenizer of `Settings.embedding_model` (`index.token_counter`). 220 leaves a 34-token margin under the 254-token window; the overlap keeps the v1.0 ratio (50/300 = 1/6). The values were chosen from the window, not tuned on any eval set.
  - `HybridIndex.build` raises `IngestionError` if any chunk exceeds the window read from the loaded model (`Embedder.max_content_tokens`), before embedding anything. `INDEX_FORMAT_VERSION` 2 → 3 forces a rebuild.
  - Freshness: the inserted chunk carries **its own** result. If it is among the candidates, its fused score, retriever ranks and cosine are used; otherwise its fused score is 0 (it was in neither candidate pool) and its cosine is computed (0 in the BM25-only baseline, which never uses embeddings). It is still inserted at the old chunk's rank (D-011).
  - Tests: `test_indexed_chunks_fit_the_embedding_window` (every indexed chunk fits the loaded model's window), `test_index_build_refuses_chunks_longer_than_the_window`, `test_inserted_current_version_keeps_its_own_score_and_similarity` (3 modes; fails on the previous code).
- **Consequence** (FakeLLM, `evals/RESULTS.md`; "before" = the same report at commit `0e5b654`):
  - 51 documents → **61 chunks** (54 before), at most 220 tokens each; 5 documents are split (handbook 5, expense policy 2026 3, salary grid 3, acceptable use 2, remote work 2026 2).
  - Dev, hybrid: all gates pass. Recall@5 100 %, MRR 0.950 → 0.952, false IDK 16 %, key fact 80 %, leak 0 %. **Up-to-date answers 100 % → 91.7 %** (still ≥ 90 %): stale-07 is now blocked by the FakeLLM gate. Its right chunk ranks first, but its own cosine is 0.393 (< 0.40) and keyword coverage 0.67 (< 0.75). Before, it passed on the 2023 version's inherited cosine. The previous 100 % was partly an artefact of the bug.
  - Dev, dense only: recall@5 96.9 % → 98.4 %, key fact 74 % → 78 %; it now passes every gate. answerable-05: cosine 0.293 → 0.685, rank 2 → 1, fact found.
  - Dev, BM25 only: up-to-date 75 % → 66.7 % (stale-11: the smaller chunk no longer contains "reimbursement", keyword coverage 0.60 < 0.75).
  - Validation, hybrid (measured, nothing tuned on it): leak 0 %; up-to-date 100 % → 85.7 %, MRR 0.879 → 0.846. val-011: a smaller acceptable-use chunk now outranks the mobile-device policy and the extractive FakeLLM quotes it.
  - **Not changed:** the FakeLLM gate (0.40 / 0.75) and the live gate (0.20), although both were set with truncated vectors and inherited cosines. Dev gates pass, so there is no dev evidence to retune; stale-07 sits 0.007 under the threshold.
  - Live re-run on the new index after this commit (single run per split; previous reports kept as `RESULTS_live_*_v1.3.md`): dev 99 calls, $0.0220; validation 31 calls, $0.0070. Leak 0 % on both; cost per question $0.00024 → $0.00021; validation false IDK 1/12 → 2/12 (val-004: the fact was in the context, the model abstained); dev faithfulness 62/64 → 58/64, all four new failures being heuristic false alarms. Case-by-case: `docs/LIVE_ANALYSIS.md` §7.
