# Model Selection for a Domain-Specific Resume Intelligence LLM

**Replacing GPT-4 Mini for resume parsing at Hidani Tech**

Author: Vishw
Date: August 2026
Assessment: Part 1 — Research & Model Selection

---

## 1. Framing the Problem

Before comparing models, it is worth being precise about what is actually being replaced, because the choice of model follows from the workload, not from leaderboard position.

The platform currently uses GPT-4 Mini for resume parsing. Resume parsing is **not** open-ended text generation. It is **faithful structured extraction**: given unstructured, human-authored text of highly variable layout, produce a rigid JSON object whose values are drawn verbatim from the input, with correct nulls where information is genuinely absent.

That framing has three consequences that drive every decision below:

1. **The hard capability is schema adherence and faithfulness, not reasoning depth.** A model that writes beautiful prose but drops a closing brace is useless here.
2. **The task is narrow and repetitive.** One schema, one output format, one domain. This is exactly the regime where a small fine-tuned model can match or beat a large general model.
3. **Long context is irrelevant.** A two-page resume is roughly 800–1,500 tokens. With instruction and JSON output, a full request is approximately 2,500 tokens. Any model with an 8K window has ample headroom; a 128K window is marketing, not capability, for this workload.

### Why replace GPT-4 Mini at all?

Four business drivers, in rough order of importance for a recruitment platform:

| Driver | Detail |
|---|---|
| **Data privacy / compliance** | Resumes are PII. Every parse currently sends candidate personal data to a third-party API. Self-hosting removes an entire class of compliance and data-residency risk. For a recruitment firm, this is arguably the strongest argument. |
| **Unit cost at scale** | Per-call API pricing scales linearly with volume. A recruitment platform parses resumes continuously. Self-hosted inference converts a variable cost into a largely fixed one. |
| **Specialization** | A model fine-tuned on the platform's exact schema can learn conventions that cannot be expressed in a prompt. This document provides measured evidence for this claim in §5. |
| **Control** | No vendor deprecation risk, no silent model updates changing output format, no rate limits. |

---

## 2. Selection Criteria

I evaluated candidates against five filters, ordered by how *hard* the constraint is. License is applied first because it is binary — a model that fails it is disqualified regardless of quality.

**Filter 1 — License.** Is it usable in a commercial product without conditions?
**Filter 2 — Hardware.** Does it QLoRA-fine-tune on a free-tier 16GB T4, and run inference on modest hardware?
**Filter 3 — Structured output.** Can it reliably emit valid, schema-conformant JSON?
**Filter 4 — Context window.** Can it hold ~2,500 tokens? (A low bar, deliberately.)
**Filter 5 — Ecosystem.** Hugging Face / PEFT / bitsandbytes support, quantized deployment path.

---

## 3. Candidate Comparison

| Model | Params | License | Context | 4-bit VRAM (est.) | Notes |
|---|---:|---|---:|---:|---|
| **Qwen3-1.7B** | 1.7B | Apache-2.0 | 32K | ~1.1 GB | Strong instruction-following per parameter; dual-mode thinking (see §4.2) |
| Qwen3-0.6B | 0.6B | Apache-2.0 | 32K | ~0.4 GB | Fastest, but weaker structural fidelity |
| Qwen2.5-1.5B-Instruct | 1.5B | Apache-2.0 | 128K | ~0.9 GB | Explicitly improved at JSON/structured output; most community QLoRA precedent |
| Qwen3-4B | 4B | Apache-2.0 | 32K | ~2.5 GB | More capable, materially slower to train and serve |
| Llama-3.2-1B / 3B | 1–3B | Llama Community | 128K | ~0.7–1.9 GB | Good models; license carries conditions |
| Gemma-2-2B | 2.6B | Gemma Terms | 8K | ~1.6 GB | Solid, but no structured-output edge; own license terms |
| Phi-3.5-mini | 3.8B | MIT | 128K | ~2.4 GB | Strong reasoner — capability this task does not use |

*VRAM figures are estimates from parameter count at 4-bit NF4 and should be treated as approximate. Measured peak usage during our actual training run is reported in §5.*

---

## 4. Decision: Qwen3-1.7B

### 4.1 Reasoning against each filter

**License — Apache-2.0.** Clean commercial use, no conditions, no attribution requirements, no MAU thresholds. For a company productizing this in a revenue-generating recruitment platform, this removes legal review from the critical path. This is a *business* constraint, not a technical footnote.

**Hardware — comfortable at both ends.** At 4-bit NF4, weights occupy roughly 1.1GB. QLoRA training fits with substantial headroom on a free Kaggle T4 (16GB), and 4-bit inference fits on a 4GB consumer laptop GPU (RTX 2050) — which I verified is the case for the deployment target, though full end-to-end local serving was not benchmarked. The practical significance: **the entire training-to-inference loop runs on free and consumer-grade hardware**, which is a direct and concrete argument for the economic viability of replacing a paid API.

**Structured output — the decisive capability.** Qwen3's improvement over the previous generation is concentrated in instruction-following, and *schema adherence is instruction-following*. This matters more than raw parameter count for our task.

**Context window — 32K, a non-issue.** Our longest dataset example is 374 words (~500 tokens); full requests run well under 2,048 tokens. I set `max_seq_length=2048` for training with room to spare. **I explicitly do not treat context window as a differentiator**, and I note this because it is a common trap: Qwen2.5-1.5B actually offers 128K versus Qwen3's 32K, and choosing on that basis would be reasoning about a spec sheet rather than about the workload.

**Ecosystem — full support.** Hugging Face Transformers, PEFT, bitsandbytes, standard `AutoModelForCausalLM` interface. GGUF quantization available for Ollama/llama.cpp deployment paths.

### 4.2 Honest cons of this choice

A selection document that lists only advantages is not an analysis. The real trade-offs:

**Dual-mode thinking is a liability here, not a feature.** Qwen3 emits `<think>` reasoning traces by default. For strict JSON output, this actively breaks parsing. Mitigation is straightforward — `enable_thinking=False` in the chat template — but it must be applied **identically at training and inference time**, and getting this wrong is a silent failure mode. Additionally, thinking mode provides little benefit for a mechanical extraction task, so we forgo nothing by disabling it.

**Less community QLoRA precedent than Qwen2.5-1.5B.** Fewer worked examples to debug against. This was a real cost during implementation: I encountered two library-version incompatibilities (an outdated `torchao` in the environment, and a TRL/Transformers major-version mismatch that removed `warmup_ratio` from `SFTConfig`). I resolved these by dropping TRL entirely and implementing the training loop with the first-party Hugging Face `Trainer` plus a hand-written loss-masking collator — which turned out to be an improvement, since it makes the completion-only loss masking explicit rather than delegated to a black box.

**Limited reasoning capacity for genuinely ambiguous resumes.** A 1.7B model will struggle with resumes requiring inference (implied dates, unlabeled sections, non-standard structures) more than a 7B would. This is an accepted trade-off: the volume of clean-to-moderate resumes vastly exceeds pathological cases, and ambiguous cases can be routed to human review.

**4-bit quantization carries a small precision cost.** NF4 quantization is lossy. For maximum accuracy one would prefer LoRA in fp16. I accepted the loss in exchange for fitting free-tier hardware — a defensible trade for a prototype, and revisitable in production where a larger GPU is available.

### 4.3 Why not the alternatives

**Why not Qwen2.5-1.5B-Instruct?** This was the closest call and my initial recommendation. It has a longer context window (irrelevant here), explicit structured-output improvements, and far more community fine-tuning precedent — which has real option value under time pressure. I chose Qwen3-1.7B for better instruction-following at comparable size, accepting the thinking-mode complexity as a manageable, known cost. **This remains a defensible alternative and would be my fallback**; had Qwen3-specific template issues consumed more than ~45 minutes, switching would have been the correct engineering call.

**Why not Llama-3.2-1B/3B?** Two reasons. The Llama Community License adds conditions (attribution, naming requirements, a 700M-MAU threshold) that, while not prohibitive, introduce commercial friction that Apache-2.0 does not. Second, at this parameter scale Qwen models show stronger JSON adherence, which is the single capability the task depends on.

**Why not Phi-3.5-mini (3.8B)?** Phi's strength is reasoning. Resume parsing is closer to template-filling than reasoning. Choosing Phi means paying roughly 2.5× the inference cost and training time for capability the task does not exercise. **Selecting a model for capabilities the workload does not use is a common and expensive mistake.**

**Why not a 7B+ model (Mistral-7B, Qwen2.5-7B)?** Does not QLoRA comfortably on free 16GB hardware, and — more importantly — inference cost and latency at recruitment-platform scale would undermine the entire economic rationale for leaving GPT-4 Mini. If self-hosting costs as much as the API, the migration has no point.

**Why not Qwen3-0.6B?** Tempting for speed, but structural fidelity degrades at that scale, and the JSON validity requirement is unforgiving. 1.7B is the smallest size I was confident would hold the schema reliably.

**Why not Gemma-2-2B?** Solid model, but an 8K context (adequate, but the smallest of the group), its own license terms rather than Apache-2.0, and no particular structured-output advantage to offset either.

---

## 5. Evidence: Measured Results

The claims above are supported by an actual fine-tuning run, not projection. Full methodology in `evaluation/EVALUATION.md`; summary here.

**Setup.** 68-example instruction-tuning dataset, split 52 train / 6 validation / 10 test with `seed=42`. QLoRA (4-bit NF4, double quant, fp16 compute) on Qwen3-1.7B. LoRA `r=16`, `alpha=32`, `dropout=0.05`, targeting all attention and MLP projections — **1.0030% of parameters trainable** (17.4M of 1.74B). Learning rate 2e-4, cosine schedule, 3 epochs, effective batch size 8 via gradient accumulation. Trained on a Kaggle T4 in **170 seconds**.

**Training dynamics.**

| Epoch | Train Loss | Val Loss |
|---:|---:|---:|
| 1 | 0.2174 | 0.1349 |
| 2 | 0.0478 | 0.0560 |
| 3 | 0.0234 | 0.0454 |

Validation loss decreased monotonically, so I used the epoch-3 checkpoint. However, the train/val gap widened across epochs (0.023 vs 0.045 at epoch 3), which is an early overfitting signal on a 52-example training set. I stopped at 3 epochs because of this trend, not despite it.

**Baseline vs fine-tuned** — identical test set, identical prompt, identical decoding (greedy).

| Metric | Baseline (zero-shot) | Fine-tuned | Δ |
|---|---:|---:|---:|
| Valid JSON | 10/10 | 10/10 | — |
| name | 1.00 | 1.00 | — |
| email | 1.00 | 1.00 | — |
| location | 1.00 | 1.00 | — |
| phone | 0.80 | 1.00 | +0.20 |
| skills overlap | 0.70 | 0.95 | +0.25 |
| **current_title** | **0.00** | **0.80** | **+0.80** |

**Interpretation.** The improvements landed precisely where baseline measurement predicted headroom existed, and nowhere else. Fields already at 1.00 remained at 1.00 — no regression, and no room to improve.

The `current_title` result is the clearest demonstration of what fine-tuning provides that prompting does not. The field scored **0.00 zero-shot** because its rule — the title of the most recent role, or `null` when no current role can be confidently identified — is a *schema convention* that was never stated in the system prompt and is not inferable from it. The base model had to guess a convention and guessed a different one. Fine-tuning taught it from 52 labeled examples. **This is the core argument for a domain-specific model: prompts can convey format, but only training can convey convention.**

The `skills` improvement (0.70 → 0.95) reflects a second learned convention: verbatim extraction discipline. The dataset was labelled with values copied exactly from the source text; the fine-tuned model learned to extract rather than normalize or paraphrase.

Notably, **valid JSON was 10/10 both before and after**. I report this rather than omit it: it shows the base model already handled structural validity, and that fine-tuning's contribution here was *semantic* (field conventions), not *syntactic*. Had I measured only JSON validity, I would have concluded fine-tuning did nothing — which is why per-field metrics matter.

### Limitations of this evidence

- **n=10 test set.** One example shifts a field score by 10 percentage points. Confidence intervals are wide. This is prototype-scale evidence, not a production benchmark.
- **12 optimizer steps total** (52 examples ÷ effective batch 8 × 3 epochs). Real, but small-scale.
- **`current_title` is derived-by-construction.** In our dataset it is always `experience[0].title`. In production, the correct design computes it deterministically in post-processing rather than asking the model. I retained it in the model output deliberately, as a controlled probe of whether fine-tuning can teach a schema convention — which it demonstrably can.
- **Test resumes are synthetic**, generated and hand-validated rather than drawn from real production traffic. Real resumes are messier.

---

## 6. Deployment Considerations

**Serving.** For a prototype, Hugging Face Transformers with 4-bit loading behind FastAPI is sufficient (implemented in `api/`). For production throughput, **vLLM** would be the natural next step — continuous batching and PagedAttention give substantially better tokens/sec under concurrent load. **Ollama** is a reasonable path for simpler self-hosted deployments.

**Quantization for inference.** GGUF Q4_K_M would be the deployment format for CPU or low-VRAM serving. The 4-bit NF4 path used in training is convenient for GPU serving but not optimal for throughput.

**Adapter vs merged weights.** The LoRA adapter is ~35MB versus ~3.5GB for the base model. Keeping them separate allows hot-swapping task-specific adapters (parsing, cover-letter generation, resume generation) against a single loaded base model — directly relevant to Hidani's stated multi-task platform. Merging is preferable only when serving a single task at maximum speed.

**What I would change before production.**
1. Larger evaluation set (200+ real, anonymized resumes) before trusting any accuracy number.
2. Move derived fields (`current_title`, total experience) out of the model and into post-processing.
3. Add experiment tracking (Weights & Biases) — omitted here for time.
4. Establish a regression suite run automatically on every retrain.
5. Benchmark actual latency and throughput under concurrent load; none of the deployment claims above are measured.

---

## 7. Summary

**Selected: Qwen3-1.7B, QLoRA fine-tuned.**

The decision rests on: Apache-2.0 licensing removing commercial friction; strong instruction-following at a size that trains on free hardware and serves on a 4GB consumer GPU; and measured evidence that fine-tuning teaches schema conventions (`current_title` 0.00 → 0.80) that prompting cannot express.

The primary trade-off accepted is limited reasoning capacity on ambiguous resumes, mitigated by the observation that the task is predominantly mechanical extraction and pathological cases can be routed to human review. The primary implementation cost was Qwen3's thinking mode, resolved by disabling it consistently across training and inference.

Qwen2.5-1.5B-Instruct remains a credible alternative and was retained as an explicit fallback throughout implementation.
