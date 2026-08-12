"""
Automated evaluation harness for the resume parsing model.

Runs the full metric suite on a set of examples and produces
a structured JSON report. Used for:
  - Baseline measurement (before fine-tuning)
  - Post-training measurement (after fine-tuning)
  - Regression testing on any future model version

Usage:
    python eval_harness.py \
        --model  Qwen/Qwen3-1.7B \
        --adapter ../training/adapter \
        --data   ../data/resumes.jsonl \
        --split  test \
        --out    results.json

Metrics computed:
    - valid_json_rate      : proportion of outputs that parse as valid JSON
    - field exact-match    : per scalar field (name, email, phone, location, current_title)
    - skills_overlap       : set-intersection recall over skills list
    - hallucination_rate   : fraction of extracted values not verbatim in source
    - null_faithfulness    : correct null rate for genuinely absent fields
"""

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path


# ------------------------------------------------------------
# Metric functions (identical to the training notebook)
# ------------------------------------------------------------

SCALAR_FIELDS = ["name", "email", "phone", "location", "current_title"]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower() if isinstance(s, str) else s


def extract_json(text: str):
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if not m:
        return None, "no_json_found"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, str(e)


def field_accuracy(expected: dict, predicted: dict) -> dict:
    """Consistent shape whether or not parsing succeeded."""
    scores = {f: 0 for f in SCALAR_FIELDS}
    scores["skills_overlap"] = 0.0
    if predicted is None:
        return scores
    for f in SCALAR_FIELDS:
        scores[f] = int(expected.get(f) == predicted.get(f))
    exp_skills = set(expected.get("skills") or [])
    pred_skills = set(predicted.get("skills") or [])
    scores["skills_overlap"] = (
        len(exp_skills & pred_skills) / max(1, len(exp_skills))
    )
    return scores


def hallucination_rate(predicted: dict, resume_text: str):
    """Fraction of extracted strings not verbatim-present in the input.
    Returns None if predicted is None."""
    if predicted is None:
        return None
    src = _norm(resume_text)
    total, ungrounded = 0, 0

    def check(v):
        nonlocal total, ungrounded
        if isinstance(v, str) and v.strip():
            total += 1
            if _norm(v) not in src:
                ungrounded += 1

    for f in SCALAR_FIELDS:
        check(predicted.get(f))
    for f in ["skills", "certifications", "languages"]:
        for item in predicted.get(f) or []:
            check(item)
    for e in predicted.get("experience") or []:
        if isinstance(e, dict):
            for k in ["company", "title", "description"]:
                check(e.get(k))
    for e in predicted.get("education") or []:
        if isinstance(e, dict):
            for k in ["institution", "degree", "field"]:
                check(e.get(k))
    return ungrounded / max(1, total)


def null_faithfulness(expected: dict, predicted: dict):
    """Correct-null rate for fields genuinely absent in the resume.
    Returns None if no null fields to test."""
    if predicted is None:
        return None
    null_fields = [f for f in SCALAR_FIELDS if expected.get(f) is None]
    if not null_fields:
        return None
    correct = sum(1 for f in null_fields if predicted.get(f) is None)
    return correct / len(null_fields)


def summarize(results: list) -> dict:
    """Aggregate metrics — always computed, never hardcoded."""
    scored = [r for r in results if r["parsed"] is not None]
    s = {"valid_json": f"{len(scored)}/{len(results)}",
         "valid_json_rate": round(len(scored) / max(1, len(results)), 3)}
    for f in SCALAR_FIELDS:
        s[f] = round(statistics.mean(
            r["field_scores"][f] for r in scored), 3) if scored else 0.0
    s["skills_overlap"] = round(statistics.mean(
        r["field_scores"]["skills_overlap"] for r in scored), 3) if scored else 0.0
    halls = [r["hallucination"] for r in results if r["hallucination"] is not None]
    s["hallucination_rate"] = round(statistics.mean(halls), 3) if halls else None
    nulls = [r["null_faith"] for r in results if r["null_faith"] is not None]
    s["null_faithfulness"] = round(statistics.mean(nulls), 3) if nulls else None
    s["null_testable_examples"] = len(nulls)
    return s


# ------------------------------------------------------------
# Model loading + inference
# ------------------------------------------------------------

def load_model(model_id: str, adapter_path: str = None, load_4bit: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"device_map": "auto"}

    if load_4bit:
        import torch
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if adapter_path and Path(adapter_path).exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"Adapter loaded from {adapter_path}")
    else:
        print("No adapter — evaluating base model (zero-shot baseline)")

    model.eval()
    return model, tok


SYSTEM_PROMPT = (
    "You extract structured resume data. Return ONLY valid JSON matching the schema. "
    "Use null for missing fields, [] for missing lists."
)


def run_inference(model, tok, instruction: str, resume_text: str,
                  max_new: int = 768) -> str:
    import torch
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"{instruction}\n\n{resume_text}"},
    ]
    text = tok.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


# ------------------------------------------------------------
# Main evaluation loop
# ------------------------------------------------------------

def evaluate(model, tok, examples: list, label: str = "") -> list:
    results = []
    for i, ex in enumerate(examples):
        resp = run_inference(model, tok, ex["instruction"], ex["input"])
        parsed, err = extract_json(resp)
        result = {
            "example_id":    i,
            "expected":      ex["output"],
            "input":         ex["input"],
            "raw_response":  resp,
            "parsed":        parsed,
            "error":         err,
            "field_scores":  field_accuracy(ex["output"], parsed),
            "hallucination": hallucination_rate(parsed, ex["input"]),
            "null_faith":    null_faithfulness(ex["output"], parsed),
        }
        results.append(result)
        status = "✅" if parsed else f"❌ {err}"
        print(f"  [{i+1}/{len(examples)}] {status}")
    return results


def print_table(summary: dict, label: str):
    print(f"\n{'─'*45}")
    print(f"  {label}")
    print(f"{'─'*45}")
    for k, v in summary.items():
        print(f"  {k:<28} {str(v):>10}")
    print(f"{'─'*45}\n")


# ------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Resume model evaluation harness")
    parser.add_argument("--model",   default="Qwen/Qwen3-1.7B", help="Base model ID")
    parser.add_argument("--adapter", default=None,              help="LoRA adapter path (omit for baseline)")
    parser.add_argument("--data",    default="../data/resumes.jsonl", help="Dataset path")
    parser.add_argument("--split",   default="test",            help="Split to evaluate: train|val|test|all")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--n_test",  type=int, default=10)
    parser.add_argument("--n_val",   type=int, default=6)
    parser.add_argument("--out",     default="eval_results.json", help="Output path")
    parser.add_argument("--no_4bit", action="store_true",        help="Disable 4-bit quantization")
    args = parser.parse_args()

    # Load data and reproduce the exact split
    data = [json.loads(l) for l in open(args.data) if l.strip()]
    random.seed(args.seed)
    random.shuffle(data)
    test_data  = data[:args.n_test]
    val_data   = data[args.n_test:args.n_test + args.n_val]
    train_data = data[args.n_test + args.n_val:]

    split_map = {"test": test_data, "val": val_data,
                 "train": train_data, "all": data}
    examples = split_map.get(args.split, test_data)
    print(f"Evaluating on {len(examples)} examples (split='{args.split}')")

    # Load model
    model, tok = load_model(args.model, args.adapter, load_4bit=not args.no_4bit)
    label = f"fine-tuned ({args.adapter})" if args.adapter else "baseline (zero-shot)"

    # Run
    print(f"\nRunning inference...")
    results = evaluate(model, tok, examples, label)
    summary = summarize(results)
    print_table(summary, label)

    # Save
    report = {
        "label":   label,
        "split":   args.split,
        "n":       len(examples),
        "seed":    args.seed,
        "model":   args.model,
        "adapter": args.adapter,
        "summary": summary,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved → {args.out}")


if __name__ == "__main__":
    main()
