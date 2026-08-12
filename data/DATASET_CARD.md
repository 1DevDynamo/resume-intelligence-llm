# Dataset Card — Resume Instruction-Tuning Dataset

**File:** `data/resumes.jsonl`
**Examples:** 68
**Task:** Structured resume extraction → JSON
**Format:** JSONL (one object per line)
**Validation status:** Zero schema violations · Zero groundedness failures · Zero duplicate identities

---

## 1. Purpose

This dataset trains a small LLM (Qwen3-1.7B) to extract structured information from resume text and return it as a schema-conformant JSON object. Each example is an instruction-tuning triple: a natural-language extraction instruction, a raw resume text, and the correct JSON output.

The dataset was built to demonstrate **coverage and label discipline**, not volume. The assessment specifies a minimum of 50 high-quality examples; quality was treated as the binding constraint.

---

## 2. Format

Each line is a JSON object with exactly three keys:

```json
{
  "instruction": "Extract structured information from the resume into the given JSON schema. Use null for missing fields.",
  "input": "<raw resume text, as if copy-pasted from a PDF>",
  "output": {
    "name": "...",
    "email": "...",
    ...
  }
}
```

**How this maps to training.** During QLoRA fine-tuning:
- `instruction` + `input` → placed in the **user turn** of the chat template
- `output` (serialised as JSON) → placed in the **assistant turn**
- Loss is computed **only on the assistant turn** (completion-only masking via `-100` labels on prompt tokens)

The format was designed around real inference usage: the same template used in training is used at inference time, so format parity is guaranteed by construction.

---

## 3. Schema

Every output object contains **all of the following keys, always** — keys are never omitted even when empty.

```json
{
  "name":          "string | null",
  "email":         "string | null",
  "phone":         "string | null",
  "location":      "string | null",
  "links": {
    "linkedin":    "string | null",
    "github":      "string | null",
    "portfolio":   "string | null"
  },
  "current_title": "string | null",
  "skills":        ["string"],
  "experience": [{
    "company":     "string",
    "title":       "string",
    "start_date":  "YYYY-MM | YYYY | null",
    "end_date":    "YYYY-MM | YYYY | present | null",
    "description": "string | null"
  }],
  "education": [{
    "institution": "string",
    "degree":      "string",
    "field":       "string | null",
    "start_date":  "YYYY-MM | YYYY | null",
    "end_date":    "YYYY-MM | YYYY | null"
  }],
  "certifications": ["string"],
  "languages":      ["string"]
}
```

---

## 4. Labelling Invariants

These rules were applied consistently across every example. Inconsistent labels teach the model inconsistency — so these are hard constraints, not guidelines.

**Rule 1 — Missing scalar → `null`.** Never `""`, never `"N/A"`, never omitting the key.

**Rule 2 — Missing list → `[]`.** Never `null` for a list field. `null` and `[]` are different types with different meanings downstream.

**Rule 3 — Verbatim-only extraction.** Every string value in `output` is a literal substring of `input` (whitespace-normalised, preserving original capitalisation and spelling). The model extracts; it does not normalise, paraphrase, or infer.

This rule has two consequences that are directly used downstream:
- **Hallucination is automatically detectable**: any extracted value that is not a substring of the input was invented.
- **Skills stay lowercase when the resume writes them lowercase.** `"pytorch"` stays `"pytorch"`. Normalisation (e.g. `→ "PyTorch"`) happens in post-processing code, not in the model.

**Rule 4 — Date format.** `YYYY-MM` when month is stated; `YYYY` when only year is given; `"present"` for ongoing roles; `null` when genuinely not stated. Months are never inferred from context.

**Rule 5 — `current_title`.** The title of the most recent experience entry, only when that entry has `end_date: "present"` or a clearly current date. `null` otherwise. When ambiguous, `null` is preferred over a guess.

**Rule 6 — Unique identities.** No name, email, or phone number is reused across examples. All identities are fictional.

---

## 5. Measured Statistics

Computed by `evaluation/validator.py` on the full 68-example file.

### Volume

| Stat | Value |
|---|---|
| Total examples | 68 |
| Input word count — min | 24 |
| Input word count — max | 374 |
| Input word count — avg | 134 |
| Skills per example — avg | 7.5 (range 3–14) |
| Experience entries — avg | 2.7 (range 0–8) |
| Instruction paraphrases | 5 (13–14× each) |

### Null / sparse coverage

| Field | Null/empty count | % of dataset |
|---|---:|---:|
| `email: null` | 2 | 3% |
| `phone: null` | 3 | 4% |
| `location: null` | 4 | 6% |
| `current_title: null` | 7 | 10% |
| `certifications: []` | 30 | 44% |
| `experience: []` | 3 | 4% |
| Has at least one present role | 51 | 75% |
| Has at least one link | 64 | 94% |

### Validation results

```
Structural issues:      0
Groundedness failures:  0
Duplicate identities:   0
```

---

## 6. Coverage Design

Examples were not generated randomly. They were built to fill a deliberate **coverage matrix** across four axes, then validated against it.

### Seniority
- Fresher / student (~12 examples)
- Mid-level 2–6 years (~20 examples)
- Senior 7+ years (~12 examples)
- Career-changer (~6 examples)

### Domain
- Software engineering
- Data / ML
- Non-tech (sales, HR, finance, operations)
- Design

### Format variation
- Clean single-column
- Two-column layout artifacts (text extracted in column order, sections interleaved)
- Bullet-heavy
- Paragraph-style descriptions
- ALL-CAPS section headers
- Non-standard section names ("Where I've Worked", "What I Know")

### Edge cases (~18 examples, added in a targeted second batch)
These were generated after a coverage audit found the first 50 examples had zero null-location and zero null-current_title cases. The gaps were identified by running `validator.py` on the initial batch and examining the coverage statistics output.

| Edge case | Count |
|---|---|
| `location` absent from resume | 3 |
| `current_title` not inferable | 7 (incl. 3 with no experience) |
| 8+ distinct roles | 2 |
| Year-only dates, no months | 2 |
| Skills embedded in prose only (no skills section) | 2 |
| No ongoing/present role | 2 |
| Two-column layout simulation | 2 |
| Very sparse resume (student, no experience) | 3 |

---

## 7. Construction Process

**Generation.** Examples were generated using a structured prompt to Claude with the schema, invariants, and coverage requirements specified. The prompt enforced: distinct fictional identities per example, realistic resume length (150–400 words), verbatim-only labelling, and the exact output schema. Examples were generated in **batches of 6–8**, each batch targeting specific coverage-matrix cells, rather than all at once — this allowed review between batches before quality problems propagated to 68 examples.

**Labelling responsibility.** Claude generated both the resume text and the output labels. Labels were accepted only when they passed automated validation (schema, groundedness, null discipline) and spot-checked by human review.

**Validation pipeline.** After each batch, `evaluation/validator.py` was run:
1. Parses every line as JSON
2. Checks all required keys present, no extra keys
3. Checks correct types for each field (`null` vs `[]`)
4. Checks no empty-string values where `null` is required
5. Checks every string value is verbatim-present in the input (groundedness)
6. Checks date format against `YYYY(-MM)?|present`
7. Reports coverage statistics and duplicate identity check

The dataset in its current state passes all checks.

**Targeted gap-fill.** After the initial 50 examples, the validator's coverage stats revealed specific gaps. A targeted second batch of 18 examples was generated to close them — documented in §6 above. This iterative, evidence-driven approach is the same process used in production data quality workflows.

---

## 8. Splitting

Used for training with `seed=42`, shuffled once and never re-shuffled:

| Split | Count | Purpose |
|---|---:|---|
| Train | 52 | Gradient updates |
| Validation | 6 | Overfitting monitoring per epoch |
| Test | 10 | Held-out evaluation, fingerprinted |

The test split is identified by a `TEST_FINGERPRINT` computed from the first 50 characters of each test example's input, and asserted before fine-tuned evaluation runs. This ensures baseline and fine-tuned results are guaranteed to compare identical examples even if the data file changes.

---

## 9. Scaling to Thousands of Examples

The assessment asks how this dataset would scale. A production-scale approach would have three stages:

**Stage 1 — Seed corpus (current, ~100 examples).** Hand-validated, high-quality examples covering the full coverage matrix. These are never discarded; they form the quality floor and the regression test set.

**Stage 2 — Synthetic expansion (~1K–5K).** The same generation prompt, with expanded coverage dimensions (more domains, more languages, more edge-case combinations). Automated validation gates every batch — no manual review of individual examples, but any batch with a >5% groundedness failure rate is rejected and regenerated. Key risk: synthetic resumes become formulaic and lack the noise of real PDFs (OCR artifacts, table-extracted text, non-ASCII characters). Mitigation: add deliberate noise injection to the generation prompt (typos, symbol corruption, line-break artifacts).

**Stage 3 — Real resume integration (~10K+).** Candidate resumes from the actual platform, with candidate consent and PII handling (names, emails, phones replaced with fictional equivalents before training). These are parsed by the current model, human-reviewed and corrected, then added as training examples. This is the **most valuable data** because it captures the real distribution — OCR quirks, regional formats, non-English names, unusual career paths — that no synthetic generator replicates. The current model's verbatim extraction rule makes review efficient: a reviewer only needs to check whether each extracted value appears in the source text, not reconstruct what the correct value should be from scratch.

**Quality control at scale.** The validator runs on every new batch. Additionally: inter-annotator agreement metrics on a shared review sample, a frozen holdout set drawn from Stage 1 that is never trained on and used only for regression, and automatic flagging of examples where the model's output disagrees significantly with a reference model (these are the informative hard cases worth human review).

**What does not scale.** The current verbatim-only labelling rule scales well — it is cheaply verifiable. What does not scale is schema changes: any modification to the output schema requires re-labelling the entire dataset, since the model learns the exact shape from every example. This argues for locking the schema early and treating it as a versioned API contract.

---

## 10. Known Limitations

- **Synthetic distribution.** All resumes are generated text. Real resumes have noise (PDF extraction artifacts, inconsistent formatting, mixed languages) not present in this dataset.
- **English only.** Non-English name variety exists, but resume text is entirely English.
- **`current_title` is derived-by-construction** (always `experience[0].title` when present). A future version should introduce cases where the two differ.
- **Link coverage is high** (94% have at least one link). Real fresher resumes often have no links. The dataset underrepresents this case.
- **Max 8 experience entries.** Very long careers (15+ roles) are not represented.
