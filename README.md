# Resume Intelligence LLM

A domain-specific resume parsing model built by QLoRA fine-tuning **Qwen3-1.7B** on a hand-validated instruction-tuning dataset, with an automated evaluation harness and a FastAPI inference service.

Built as a prototype for replacing a general-purpose hosted API (GPT-4 Mini) with a self-hosted, task-specific model for structured resume extraction.

---

## Why replace a hosted API?

Four reasons drove this prototype:

| Driver | Detail |
|---|---|
| **Cost** | Per-call API pricing scales linearly with resume volume; a self-hosted 1.7B model does not. |
| **Data privacy** | Resumes are PII. Self-hosting keeps candidate data inside our own infrastructure — a compliance argument, not just a cost one. |
| **Specialisation** | A model fine-tuned on our exact schema learns conventions a prompt cannot reliably convey (demonstrated below). |
| **Control** | No vendor lock-in, no silent model updates changing output behaviour. |

---

## Results

Baseline = the same Qwen3-1.7B, zero-shot, same prompt, same test examples. Only the LoRA adapter differs.

| Metric | Baseline | Fine-tuned | Δ |
|---|---:|---:|---|
| Valid JSON | 10/10 | 10/10 | — |
| name (exact match) | 1.00 | 1.00 | — |
| email (exact match) | 1.00 | 1.00 | — |
| location (exact match) | 1.00 | 1.00 | — |
| phone (exact match) | 0.80 | **1.00** | **+0.20** |
| skills (set overlap) | 0.70 | **0.95** | **+0.25** |
| **current_title (exact match)** | **0.00** | **0.80** | **+0.80** |

**Training loss:** 0.217 → 0.048 → 0.023
**Validation loss:** 0.135 → 0.056 → 0.045 (monotonically decreasing — no overfitting signal within 3 epochs)

### How to read these numbers

The improvements landed exactly where headroom existed, and nowhere else. Fields already at 1.00 stayed at 1.00; the three fields with gaps all moved.

**`current_title` (0.00 → 0.80) is the headline result.** The dataset defines `current_title` as the title of the most recent role, or `null` when no current role is identifiable. This convention is never stated in the system prompt and is not inferable from it — so zero-shot the model scored 0.00, guessing a different convention every time. Fine-tuning taught it from labelled examples. **This is the clearest demonstration in the project of what SFT does that prompting does not: it teaches schema conventions, not just formatting.**

**Valid JSON was 10/10 both before and after.** Reported deliberately rather than omitted: the base model already handled structural validity, so fine-tuning's value here was *semantic* (field conventions), not *syntactic*. Choosing metrics that could only show improvement would have made the evaluation less honest, not more impressive.

### Honest limitations

- **Test set is n=10.** One example shifts `current_title` by 10 points. Confidence intervals are wide; this is prototype-scale evidence, not a production benchmark.
- **52 training examples, 12 optimizer steps.** The gains are real but the scale is small.
- **Train/val loss gap widened** (0.023 vs 0.045 by epoch 3). Validation loss was still falling, so epoch 3 was kept — but a 4th or 5th epoch would likely overfit at this dataset size.
- **`current_title` is derived-by-construction.** In the dataset it is always `experience[0].title`, so the production-correct design computes it in post-processing rather than asking the model. It was kept in the model output here as a *controlled probe* of whether fine-tuning can teach a schema convention. It succeeded as a probe; it should not ship this way.

---

## Project structure

```
resume-intelligence-llm/
├── data/
│   ├── resumes.jsonl              # 68-example instruction-tuning dataset
│   └── DATASET_CARD.md            # schema, invariants, coverage statistics
├── research/
│   └── model_selection.md         # model evaluation and selection rationale
├── training/
│   ├── train_qwen3_lora.ipynb     # end-to-end QLoRA pipeline
│   ├── adapter/                   # trained LoRA adapter weights
│   └── results/
│       ├── baseline_results.json  # per-example zero-shot outputs
│       ├── finetuned_results.json # per-example fine-tuned outputs
│       └── comparison.json        # computed metrics + full training config
├── evaluation/
│   ├── validator.py               # schema + groundedness validator
│   ├── eval_harness.py            # automated metric computation
│   └── EVALUATION.md              # evaluation methodology
├── api/
│   ├── main.py                    # FastAPI inference service
│   ├── schema.py                  # Pydantic models (contract + validation)
│   ├── config.py                  # environment-driven configuration
│   ├── requirements.txt
│   └── .env.example
├── .gitignore
└── README.md
```

---

## Setup

### Requirements

- Python 3.10+
- For **inference**: ~2GB VRAM at 4-bit (runs on a 4GB consumer GPU), or CPU
- For **training**: 16GB VRAM (developed on a free Kaggle T4)

### Run the API

```bash
cd api
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python main.py
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### Example request

```bash
curl -X POST http://localhost:8000/parse \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Aarav Mehta\nPune, India\naarav@example.com | +91 98765 12340\n\nExperience\nSoftware Engineer, Zeta Systems\nJan 2024 - Present\nBuilt REST APIs in Node.js.\n\nSkills\nPython, Node.js, Docker"
  }'
```

Response:

```json
{
  "data": {
    "name": "Aarav Mehta",
    "email": "aarav@example.com",
    "phone": "+91 98765 12340",
    "location": "Pune, India",
    "links": {"linkedin": null, "github": null, "portfolio": null},
    "current_title": "Software Engineer",
    "skills": ["Python", "Node.js", "Docker"],
    "experience": [{
      "company": "Zeta Systems",
      "title": "Software Engineer",
      "start_date": "2024-01",
      "end_date": "present",
      "description": "Built REST APIs in Node.js."
    }],
    "education": [],
    "certifications": [],
    "languages": []
  },
  "warnings": [],
  "latency_ms": 1840
}
```

### Reproduce training

Upload `data/resumes.jsonl` as a Kaggle dataset, open `training/train_qwen3_lora.ipynb` with a **T4 GPU** accelerator and internet enabled, and run cells in order.

> **Note:** Cell 0 uninstalls `torchao` (Kaggle ships a version incompatible with current PEFT). **Restart the session after Cell 0** before continuing — the module must be cleared from memory, not just disk.

All randomness is seeded (`SEED=42`). The test split is fingerprinted and asserted before the fine-tuned evaluation, so baseline and fine-tuned results are guaranteed to be measured on identical examples.

---

## Configuration

All settings are environment variables (see `.env.example`) — nothing is hardcoded, so the same code runs on a laptop and a GPU server.

| Variable | Default | Purpose |
|---|---|---|
| `BASE_MODEL` | `Qwen/Qwen3-1.7B` | Base model ID |
| `ADAPTER_PATH` | `../training/adapter` | LoRA adapter location |
| `LOAD_IN_4BIT` | `true` | 4-bit NF4 quantization; set `false` with >8GB VRAM |
| `MAX_NEW_TOKENS` | `768` | Generation cap |
| `DO_SAMPLE` | `false` | Greedy decoding — extraction is deterministic, not creative |
| `ENABLE_THINKING` | `false` | **Must stay false.** See below. |

### On `ENABLE_THINKING`

Qwen3 emits `<think>` reasoning traces by default, which break strict JSON parsing. It is disabled **identically in training and inference**. Train/inference format parity is the most common silent cause of a fine-tuned model underperforming — the model must see at inference exactly the format it was trained on.

---

## Design decisions

**Model — Qwen3-1.7B.** Apache-2.0 (clean commercial use, no legal review on the critical path), strong instruction-following per parameter, QLoRA-trainable on a free T4, and 4-bit inference fits a 4GB consumer GPU. Context window was *not* a selection factor: a two-page resume plus instruction and JSON output is ~2,500 tokens, far inside any candidate model's window. Full rationale, including why Llama-3.2, Phi-3.5 and 7B+ models were rejected, is in [`research/model_selection.md`](research/model_selection.md).

**QLoRA over full fine-tuning.** 17.4M trainable parameters (1.003% of 1.74B). Full fine-tuning is infeasible on 16GB; 4-bit NF4 costs a small amount of precision versus fp16 LoRA, which is an acceptable trade for fitting free-tier hardware.

**LoRA targets attention *and* MLP layers.** The common minimal setup is `q_proj,v_proj` only. MLP layers were included because the task is teaching new *output conventions* (schema shape, null rules), not steering style — MLP layers carry more of that behaviour.

**Explicit loss masking.** Prompt tokens are labelled `-100` so cross-entropy ignores them; loss is computed only on the JSON completion. Without this the model would be trained to generate resumes, not parse them. Implemented directly rather than via a trainer abstraction, and asserted at runtime.

**Verbatim-only extraction.** The dataset labels every value as a literal substring of the input, and normalisation (e.g. `pytorch` → `PyTorch`) happens in **code, not the model**. Asking a 1.7B model to normalise means asking it to invent a taxonomy it was never taught — that is hallucination by design. It also preserves the project's best faithfulness check: every extracted value can be automatically verified as grounded in the source text.

**Pydantic does double duty.** The same models define the API response contract *and* validate raw model output, so malformed generations surface as a clean `422` rather than reaching the caller.

**Groundedness checking runs in production.** The hallucination metric from offline evaluation runs per-request and returns non-fatal `warnings` — the same signal, surfaced at runtime.

---

## Evaluation

The evaluation harness ([`evaluation/`](evaluation/)) is automated and measures:

- **JSON validity** — does the output parse and conform to the schema?
- **Field-level accuracy** — exact match for scalars, set overlap for lists
- **Hallucination rate** — fraction of extracted values not verbatim-present in the input resume
- **Null faithfulness** — when a field is genuinely absent, does the model return `null` instead of inventing a value?
- **Model comparison** — baseline vs fine-tuned on a fingerprint-asserted identical test set

The same `validator.py` validates both the training labels and the model outputs, since both answer the same question: does this JSON conform to the schema and the invariants? See [`evaluation/EVALUATION.md`](evaluation/EVALUATION.md) for methodology and regression-testing approach.

---

## Dataset

68 hand-validated instruction-tuning examples. Deliberately built for **coverage, not volume** — resumes span fresher through senior across software, data, non-tech and design, with ~15 examples targeting edge cases: missing email/phone/location, year-only dates, no identifiable current role, 8+ role histories, skills embedded in prose, two-column layout artifacts, and near-empty resumes.

Validation across all 68 examples reports **zero schema violations, zero groundedness failures, zero duplicate identities**. Coverage statistics and the full schema specification are in [`data/DATASET_CARD.md`](data/DATASET_CARD.md).

---

## Known limitations & next steps

- Test set of 10 examples is too small for confident metrics — scale to a few hundred held-out resumes.
- No experiment tracking (W&B/MLflow) — training config is captured in `comparison.json` instead.
- Single-request inference; no batching. vLLM or Ollama would be the production serving path.
- Real resumes arrive as PDFs. A text-extraction stage (and its failure modes) sits upstream of this model and is not covered here.
- `current_title` should move to post-processing (see limitations above).
- No RAG or vector database, deliberately — resume *parsing* is closed-form extraction, not retrieval. Embeddings become relevant for resume *search and matching*, which is a separate platform capability.

---

## License

The Qwen3-1.7B base model is Apache-2.0. Dataset examples are synthetic; all names, emails and phone numbers are fictional.
