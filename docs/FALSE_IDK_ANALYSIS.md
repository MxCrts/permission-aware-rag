# False "I don't know" - analysis on the dev set (v1.1)

> **Superseded in v1.2 (D-029, D-030).** The validation set showed that the 0.59 threshold chosen here did not generalise (FakeLLM: 12 % false refusals on dev, 27.3 % on validation). The threshold was removed, and in live mode answerability is now decided by the LLM behind a loose gate. Live dev: 0 % false refusals; live validation: 9.1 %. See [`LIVE_ANALYSIS.md`](LIVE_ANALYSIS.md). This page is kept as the record of the v1.1 reasoning.

**Question:** in v1.0, 8 of the 50 answerable dev cases (16 %) were answered "I don't know". Can the relevance filter be adjusted to reach **≤ 8 %** without degrading the leak rate (0 %) or the correct-"I don't know" rate (≥ 85 %)?

**Answer:** no, not with the current models. The best non-degrading setting brings false refusals to **12 %** (6/50). The rest of this page shows why. All numbers come from `scripts/analyze_refusals.py` on `evals/dev.jsonl`. The validation set was not used.

## 1. The 8 false refusals in v1.0

There are two places where the pipeline can refuse:
- **Relevance gate**, before generation. It refuses unless the best chunk's cosine similarity is ≥ 0.40 **or** one chunk contains ≥ 75 % of the question keywords.
- **Generator abstention** (FakeLLM). It refuses unless the sentences it selected cover ≥ 50 % of the question keywords.

| Case | Question | Cause (v1.0) | Expected chunk (rank) | Top chunk cosine | Keyword coverage | Best sentence cosine | v1.1 |
|---|---|---|---|---|---|---|---|
| answerable-40 | Who is the ready-now successor for the CEO role? | generator (keywords "successor" vs "succession", "CEO" vs "Chief Executive Officer") | hr-exec-succession (1) | 0.621 | 0.60 | **0.593** | ✅ answered correctly |
| paraphrase-06 | Where can I anonymously denounce my supervisor's inappropriate behaviour? | generator | hr-speak-up (1) | 0.510 | 0.20 | **0.594** | ⚠️ answers, but quotes the wrong sentence (key fact missing) |
| paraphrase-01 | If I'm unwell, how early do I have to tell my boss? | generator | hr-sick-leave (1) | 0.405 | 0.25 | 0.535 | ❌ |
| paraphrase-02 | How much time off do new mothers get after giving birth? | generator | hr-parental-leave (1) | 0.537 | 0.25 | 0.552 | ❌ |
| paraphrase-03 | Who do I call when my computer breaks? | generator | it-service-desk (1) | 0.407 | 0.33 | 0.446 | ❌ |
| paraphrase-05 | Will I get a new notebook computer soon? Mine is three years old. | relevance gate | it-laptop-hardware (4) | 0.366 | 0.25 | 0.514 | ❌ |
| paraphrase-08 | Am I allowed a premium cabin seat on a long-haul trip? | relevance gate | fin-travel-booking (1) | 0.309 | 0.25 | 0.414 | ❌ |
| paraphrase-09 | How do I obtain a program that isn't available on my machine? | relevance gate | it-software-installation (2) | 0.349 | 0.20 | 0.514 | ❌ |

*Best sentence cosine* = the highest MiniLM similarity between the question and any sentence of the 5 retrieved chunks, each embedded with its document title.

**Retrieval is not the problem.** The expected chunk is in the top 5 in all 8 cases, and ranked first in 6. Every failure is a *decision* failure: the pipeline had the right text and chose not to answer. 7 of 8 are paraphrases, i.e. questions that share almost no words with the document.

## 2. Why 8 % is out of reach without degrading

Any refusal rule has to separate these cases from the 12 **unanswerable** cases, which must still get "I don't know". On the same signals, the unanswerable cases reach:

| Signal | Max over unanswerable cases | False refusals above that max |
|---|---|---|
| Top chunk cosine | 0.508 (unanswerable-02, company cars) | 3 of 8 (0.510, 0.537, 0.621) |
| Best sentence cosine | **0.577** (unanswerable-06, Singapore dress code) | 2 of 8 (0.593, 0.594) |
| Keyword coverage | 0.50 | 1 of 8 |

Six of the false refusals look *less* relevant than the most relevant unanswerable question. For example, "Who do I call when my computer breaks?" scores 0.446, while "What is the dress code for the Singapore office?" (no Singapore office exists) scores 0.577. No threshold on these signals, alone or combined, can accept the first and reject the second.

Measured sweep (hybrid, dev; gate cosine × gate keyword coverage × sentence threshold, 30 combinations):

| Gate cosine | Gate keywords | Sentence threshold | False IDK | Correct IDK | Leak |
|---|---|---|---|---|---|
| 0.40 | 0.75 | none (v1.0) | 16 % | 91.7 % | 0 % |
| 0.40 | 0.75 | 0.60 | 16 % | 91.7 % | 0 % |
| **0.40** | **0.75** | **0.58-0.59** | **12 %** | **91.7 %** | **0 %** |
| 0.40 | 0.75 | 0.55 | 10 % | **75.0 %** ✗ | 0 % |
| 0.35 | 0.75 | 0.58 | 12 % | 91.7 % | 0 % |
| 0.30 | 0.50 | 0.55 | 10 % | **58.3 %** ✗ | 0 % |

Lowering the gate alone gains nothing. The 3 gated cases have a best-sentence cosine of 0.41-0.51, so the generator refuses them anyway. The lowest false-refusal rate measured with correct IDK ≥ 85 % is 12 %. The leak rate stays at 0 % in every configuration: it does not depend on these thresholds (see D-005).

**Stronger signal tried and rejected: a cross-encoder.** `cross-encoder/ms-marco-MiniLM-L-6-v2` reads the question and each sentence together. It did not separate the cases either: "Who do I call when my computer breaks?" scored −8.3, below 7 of the 12 unanswerable cases (max −0.34). It also added ~355 ms per question on CPU. It is trained on web search relevance, not on answerability.

## 3. What was changed

1. **FakeLLM** now scores each sentence by keyword overlap **plus** semantic similarity to the question. It answers if keyword coverage ≥ 50 % **or** the best sentence cosine is ≥ **0.59**. It uses the same MiniLM model as the index, so there is no new dependency.
2. **The relevance gate is unchanged** (0.40 / 0.75). Lowering it gained nothing and let more off-topic questions reach the generator, which would mean more paid calls in live mode.
3. **Thresholds tightened** in `evals/thresholds.yaml`: `false_idk_rate ≤ 0.14` (was 0.20) and `answer_accuracy ≥ 0.80` (was 0.75).

## 4. Honest caveats

- **The margin is tiny.** The sentence threshold sits in a window of [0.578, 0.593] between the most relevant unanswerable case and the false refusals it fixes. It was tuned on these very cases. Expect it to move on the validation set. That is what the validation set is for.
- **The two fixed cases are not both good answers.** paraphrase-06 no longer refuses, but the extractor picks a sentence without the phone number. The answer-accuracy metric records this.
- **This is a FakeLLM limitation, not a retrieval one.** A real LLM reads the 5 retrieved chunks and can answer the 6 remaining paraphrases. Only the 3 gated cases would stay blocked, since the gate runs before any model, which means **6 %** false refusals caused by the gate. That figure is an inference from the gate decisions above, **not a measurement**: the live evaluation has not been run.
- **Possible next levers, not implemented:** a larger embedding model (e.g. bge-small/base), which would break the "small model" constraint; an answerability classifier trained on labelled data; or letting the live LLM decide on the borderline band (cosine 0.30-0.40) instead of the gate, which costs more calls.
