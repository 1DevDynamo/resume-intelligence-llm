# Evaluation Methodology — Resume Intelligence Model

**Assessment Part 4 — Evaluation Framework**

---

## 1. Why Standard Metrics Do Not Fit This Task

Resume parsing is not classification and it is not free-text generation. It is **faithful structured extraction**, and that framing determines which metrics are meaningful.

Consider what a single "accuracy" number would fail to capture:

- A model returns perfectly valid JSON with every field confidently filled — but three values were invented. Structurally flawless, semantically dangerous.
- A model extracts every field correctly but returns `"phone": ""` instead of `null`, breaking downstream consumers that check for null.
- A model gets 9 of 10 skills right. Exact-match scores this as a failure; it is clearly a partial success.

The task therefore requires a **layered evaluation**, where each layer answers a different question:

| Layer | Question | Failure mode it catches |
|---|---|---|
| 1. Structural | Is the output parseable and schema-conformant? | Malformed JSON, missing keys, wrong types |
| 2. Field-level | Are individual values correct? | Extraction errors |
| 3. Faithfulness | Was anything invented? | Hallucination |
| 4. Null discipline | Are absent fields correctly empty? | Fabrication on sparse resumes |
| 5. Comparative | Is version B better than version A? | Regression across retrains |

A metric at any single layer is insufficient. This document specifies all five.

---

## 2. Metrics

### 2.1 Valid JSON Rate (Layer 1)

**Definition:** proportion of test examples where the model's output contains a JSON object that parses successfully and validates against the schema.

**Implementation:** `extract_json()` isolates the first `{...}` block via regex and attempts `json.loads()`. The result is then validated against Pydantic models (`api/schema.py`) which enforce key presence and types.

**Why Pydantic does double duty:** the same models serve as the API response contract *and* the offline schema validator. One definition, two consumers — no drift between what evaluation checks and what production enforces.

**Known limitation:** the greedy `\{.*\}` regex assumes a single JSON object per response. Trailing commentary after the JSON would be captured incorrectly. This did not occur in our test runs but is a real fragility; a production version would use a stricter parser or constrained decoding.

---

### 2.2 Field-Level Exact Match (Layer 2)

**Definition:** for each scalar field (`name`, `email`, `phone`, `location`, `current_title`), the proportion of examples where predicted value equals expected value exactly.

**Why exact match rather than fuzzy:** these fields feed downstream systems that key on exact values (email deduplication, phone dialing). A "nearly correct" email is a wrong email. Exact match is the honest metric for the actual use.

**Why per-field rather than aggregate:** this is the single most important methodological choice in this evaluation. An aggregate score would have concealed the most informative result in the entire project — see §4.

---

### 2.3 Skills Set Overlap (Layer 2)

**Definition:** `|expected ∩ predicted| / |expected|`

**Why not exact match:** skills are an unordered set of variable length. A model returning `["Python", "Docker"]` against an expected `["Python", "Docker", "AWS"]` is 67% right, not 0% right. Exact list comparison would discard that signal entirely.

**Why recall-oriented:** the denominator is the *expected* set, so this measures how much of the ground truth was found. For a recruitment platform, a missed skill means a missed candidate match — worse than an extra skill, which a recruiter can ignore. The metric reflects that asymmetry deliberately.

**Extension for production:** report precision alongside recall to catch over-extraction, and compute F1. Omitted here for scope.

---

### 2.4 Hallucination Rate (Layer 3)

**Definition:** proportion of extracted string values that do **not** appear verbatim in the input resume text (whitespace-normalized, case-insensitive).

**Why this works — and why it required a dataset design decision.** This metric is only possible because the dataset was deliberately labelled **verbatim-only**: every value in every `output` was required to be a literal substring of its `input`. That labeling rule was chosen partly for consistency, but primarily because it makes hallucination **automatically detectable without a reference answer**.

The consequence is significant: hallucination can be measured on *any* resume, including production traffic where no ground-truth label exists. If an extracted value is not present in the source text, the model invented it — no human annotation required.

**This is why the model extracts skills verbatim rather than normalizing them.** Asking the model to normalize (`"pytorch"` → `"PyTorch"`) would have destroyed this check, since normalized values are by definition not substrings of the input. Normalization is instead performed downstream in deterministic code, where it is 100% reliable and free.

**Implementation:** `hallucination_rate()` (offline) and `groundedness_warnings()` (`api/main.py`, at request time). The same signal runs in evaluation and in production.

**Known limitation:** substring matching cannot detect *semantic* hallucination — a value copied from the resume but assigned to the wrong field (e.g. a previous employer placed in `education.institution`). Field-level exact match catches this on labelled data; on unlabelled production data it would not be detected.

---

### 2.5 Null Faithfulness (Layer 4)

**Definition:** for examples where at least one scalar field is genuinely absent from the resume (`expected` is `null`), the proportion of those fields the model correctly returns as `null`.

**Why this needs its own metric:** it is the hallucination variant that exact-match actively rewards the wrong behavior on. A model that fills every field always scores better on naive completeness measures, while being precisely the dangerous behavior — inventing a phone number for a candidate who did not provide one is worse than returning nothing.

The dataset was built to make this measurable: 4 examples with no `location`, 7 with no inferable `current_title`, 3 with no `email`, 2 with no `phone`, plus sparse resumes with no experience section at all. These were not incidental — they were generated deliberately after a coverage audit found the first dataset iteration had **zero** null-location and zero null-current_title cases.

**Implementation:** `null_faithfulness()`. Returns `None` for examples with no null fields, so the aggregate is computed only over testable cases.

---

### 2.6 Training Loss Trajectory (diagnostic, not a task metric)

Train and validation cross-entropy are logged per epoch. **These are explicitly not task metrics.** A model can show excellent loss curves and still produce unusable output — loss measures token prediction, not extraction correctness.

Their role is narrower: validation loss turning upward is the overfitting signal that determines when to stop training. That is all they are used for here.

---

## 3. Comparing Two Model Versions

Comparison is only meaningful if the two runs differ in exactly one variable. The protocol enforces this:

**Held constant:** test examples, system prompt, instruction text, chat template, `enable_thinking=False`, greedy decoding (`do_sample=False`), `max_new_tokens`, all scoring functions.

**Varied:** only the presence of the LoRA adapter.

**Split integrity.** The train/val/test split is created once with `seed=42` and reused. A `TEST_FINGERPRINT` is computed from the test examples and asserted before the fine-tuned evaluation runs:

```python
assert hash(tuple(ex["input"][:50] for ex in test_data)) == TEST_FINGERPRINT, \
    "TEST SET CHANGED — comparison would be invalid!"
```

This exists because an earlier version of the notebook re-loaded and re-shuffled the data between the baseline and fine-tuned evaluations. It happened to produce the same split because the seed was identical — but the comparison was correct by accident rather than by design. The assertion makes it correct by construction.

**Determinism.** Greedy decoding means the same input produces the same output on every run. This is a deliberate choice for extraction — there is no reason to sample when there is one correct answer — and it makes results reproducible.

---

## 4. Results

### 4.1 Baseline vs Fine-Tuned

Qwen3-1.7B, 10 held-out test examples, identical conditions.

| Metric | Baseline | Fine-tuned | Δ |
|---|---:|---:|---:|
| Valid JSON | 10/10 | 10/10 | — |
| name | 1.00 | 1.00 | — |
| email | 1.00 | 1.00 | — |
| location | 1.00 | 1.00 | — |
| phone | 0.80 | 1.00 | +0.20 |
| skills overlap | 0.70 | 0.95 | +0.25 |
| **current_title** | **0.00** | **0.80** | **+0.80** |

*Hallucination rate and null faithfulness were implemented after this run and are pending re-execution; see §6.*

### 4.2 Training dynamics

| Epoch | Train Loss | Val Loss |
|---:|---:|---:|
| 1 | 0.2174 | 0.1349 |
| 2 | 0.0478 | 0.0560 |
| 3 | 0.0234 | 0.0454 |

Validation loss decreased monotonically, so the epoch-3 checkpoint was used. The widening train/val gap (0.023 vs 0.045) is an early overfitting indicator on a 52-example training set; training was stopped at 3 epochs because of this trend.

### 4.3 Interpretation

**The improvements landed exactly where baseline measurement predicted headroom, and nowhere else.** Fields at 1.00 stayed at 1.00 — no regression, no room to gain. This pattern is itself evidence that the gains are real rather than noise.

**`current_title` (0.00 → 0.80) is the central result.** The field's rule — the title of the most recent role, `null` when no current role is identifiable — is a *schema convention*, never stated in the system prompt and not inferable from it. The base model had to invent a convention and invented a different one. Fifty-two labelled examples taught it ours.

This is the strongest available argument for a domain-specific model over prompt engineering: **a prompt can specify format; only training can transmit convention.**

**`skills` (0.70 → 0.95)** reflects a second learned convention — verbatim extraction discipline over normalization or paraphrase.

**Valid JSON was 10/10 both before and after, and this is reported rather than omitted.** It shows the base model already handled structural validity and that fine-tuning's contribution was semantic, not syntactic. Had JSON validity been the only metric, the conclusion would have been "fine-tuning changed nothing" — which is precisely why per-field measurement matters.

---

## 5. Regression Testing

**Approach.** The 10-example test set, fixed by `seed=42` and verified by fingerprint, serves as the regression suite. Any retrained model runs the identical harness and produces a directly comparable metrics table.

**Gate criteria for accepting a new model version:**

1. Valid JSON rate must not decrease.
2. No individual field may drop by more than 0.10 versus the current production model.
3. Hallucination rate must not increase.
4. Null faithfulness must not decrease.
5. Aggregate field accuracy should improve, or the change should be justified by another gain.

**Why per-field gates rather than an aggregate threshold:** an aggregate can stay flat while one field collapses and another improves. For a recruitment platform, a silent regression in email extraction is a production incident regardless of what the mean says.

**Production extension.** The current suite is 10 synthetic examples — adequate for a prototype, insufficient for production. A production regression suite would include: a larger frozen set (200+ real, anonymized resumes), every resume that previously triggered a bug (a growing corpus of known-hard cases), and stratification by resume type so per-segment regressions are visible.

---

## 6. Automation

Evaluation runs end-to-end without manual inspection:

```
evaluate(model, tok, test_data, label)
    → run_inference()          # identical prompt/decode path for all versions
    → extract_json()           # Layer 1
    → field_accuracy()         # Layer 2
    → hallucination_rate()     # Layer 3
    → null_faithfulness()      # Layer 4
summarize(results)             # aggregation, computed never hardcoded
```

`comparison.json` is generated from the actual result objects rather than transcribed by hand — an earlier version hardcoded the numbers, which would have silently misreported if the data changed.

**`validator.py` runs the same checks against the dataset itself**, catching label inconsistencies before training. Structural validation, groundedness, and null discipline are identical problems whether the JSON came from a human annotator or from the model — so it is the same code. This is how the dataset coverage gaps in §2.5 were discovered.

---

## 7. Limitations

Stated plainly, because an evaluation that does not disclose its own weaknesses cannot be trusted:

- **n=10 test set.** One example shifts a field score by 10 points. Confidence intervals are wide and no statistical significance is claimed. This is prototype-scale evidence.
- **12 optimizer steps** (52 examples ÷ batch 8 × 3 epochs). Improvements are real but small-scale.
- **Synthetic test data.** Generated and hand-validated, not production traffic. Real resumes are messier — OCR artifacts, tables, images, multi-column PDFs.
- **`current_title` is derived-by-construction.** In this dataset it is always `experience[0].title`. The production-correct design computes it deterministically in post-processing rather than asking the model. It was retained in model output deliberately as a controlled probe of convention learning — and it worked as a probe, but it is not how the field should ship.
- **No experience/education entry-level scoring.** Only scalar fields and skills are scored. A complete evaluation would measure list-level precision and recall over experience and education entries ("did it find all three roles?"). This is the largest gap in the current harness.
- **No latency or throughput measurement.** Not benchmarked.
- **Hallucination and null-faithfulness metrics are implemented but not yet re-run** against the trained model; the §4.1 table predates them.

---

## 8. What Production Evaluation Would Add

1. **Human-in-the-loop review** on a sample of production outputs, feeding corrections back as training data.
2. **Confidence estimation** — surface low-confidence extractions for human review rather than returning them silently.
3. **Stratified reporting** by resume type (fresher, senior, non-English, multi-column) to catch segment-specific regressions.
4. **Experiment tracking** (Weights & Biases) linking every metric to its exact config and data version.
5. **Automated regression on every retrain**, gated in CI.
6. **Drift monitoring** — hallucination rate on live traffic requires no labels, making it a viable production health signal.
