"""
Resume Intelligence API — inference service for the fine-tuned
Qwen3-1.7B QLoRA resume parser.

Design notes:
  - The model is loaded ONCE at startup (lifespan), not per request.
    Loading a 1.7B model per request would add ~30s of latency.
  - Raw model output is parsed and validated through Pydantic before
    being returned, so malformed generations surface as a clean 422
    rather than corrupt JSON reaching the caller.
  - A groundedness check flags values that do not appear verbatim in
    the input resume — the same hallucination signal used in offline
    evaluation, surfaced at request time as warnings.
"""

import json
import logging
import re
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from config import settings
from schema import (HealthResponse, ParsedResume, ParseRequest,
                    ParseResponse)

logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("resume-api")

# Populated at startup
STATE: dict = {"model": None, "tokenizer": None, "adapter_loaded": False}


# --------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------
def load_model():
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    logger.info("Loading tokenizer: %s", settings.BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL)

    kwargs = {"device_map": "auto"}
    if settings.LOAD_IN_4BIT and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("Loading base model in 4-bit (NF4)")
    else:
        logger.info("Loading base model in full precision")

    model = AutoModelForCausalLM.from_pretrained(settings.BASE_MODEL, **kwargs)

    adapter_loaded = False
    if settings.LOAD_ADAPTER:
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, settings.ADAPTER_PATH)
            adapter_loaded = True
            logger.info("LoRA adapter loaded from %s", settings.ADAPTER_PATH)
        except Exception as e:
            # Degraded mode rather than a hard failure: the base model
            # still parses resumes, just without the fine-tuned schema
            # conventions. Logged loudly and reported via /health.
            logger.error("Adapter load FAILED (%s) — serving base model only", e)

    model.eval()
    return model, tokenizer, adapter_loaded


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model, tokenizer, adapter_loaded = load_model()
        STATE.update(model=model, tokenizer=tokenizer, adapter_loaded=adapter_loaded)
        logger.info("Startup complete on device=%s", settings.DEVICE)
    except Exception:
        logger.exception("FATAL: model failed to load")
        raise
    yield
    STATE.clear()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Resume Intelligence API",
    description="Structured resume parsing using a QLoRA fine-tuned Qwen3-1.7B.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------
def extract_json(text: str):
    """Pull the first JSON object out of the raw generation."""
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if not m:
        return None, "no JSON object found in model output"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, f"malformed JSON: {e}"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def groundedness_warnings(parsed: dict, resume_text: str) -> list[str]:
    """Flag extracted values that are not verbatim-present in the input.
    The model was trained on verbatim-only labels, so an ungrounded
    value indicates a likely hallucination."""
    src = _norm(resume_text)
    warnings: list[str] = []

    def check(value, path: str):
        if isinstance(value, str) and value.strip():
            if _norm(value) not in src:
                warnings.append(f"'{path}' not found verbatim in resume: {value!r}")

    for f in ["name", "email", "phone", "location", "current_title"]:
        check(parsed.get(f), f)
    for f in ["skills", "certifications", "languages"]:
        for i, item in enumerate(parsed.get(f) or []):
            check(item, f"{f}[{i}]")
    for i, e in enumerate(parsed.get("experience") or []):
        if isinstance(e, dict):
            for k in ["company", "title"]:
                check(e.get(k), f"experience[{i}].{k}")
    for i, e in enumerate(parsed.get("education") or []):
        if isinstance(e, dict):
            for k in ["institution", "degree"]:
                check(e.get(k), f"education[{i}].{k}")
    return warnings


def generate(resume_text: str, instruction: str) -> str:
    model, tok = STATE["model"], STATE["tokenizer"]
    messages = [
        {"role": "system", "content": settings.SYSTEM_PROMPT},
        {"role": "user", "content": f"{instruction}\n\n{resume_text}"},
    ]
    # Format parity with training is critical — same template,
    # same thinking setting, same system prompt.
    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=settings.ENABLE_THINKING,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=settings.MAX_NEW_TOKENS,
            do_sample=settings.DO_SAMPLE,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if STATE.get("model") is not None else "model_not_loaded",
        model_id=settings.BASE_MODEL,
        adapter_loaded=STATE.get("adapter_loaded", False),
        device=settings.DEVICE,
    )


@app.post("/parse", response_model=ParseResponse)
def parse_resume(req: ParseRequest):
    if STATE.get("model") is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    started = time.time()
    instruction = req.instruction or settings.DEFAULT_INSTRUCTION

    # 1. Generate
    try:
        raw = generate(req.resume_text, instruction)
    except torch.cuda.OutOfMemoryError:
        logger.exception("CUDA OOM during generation")
        raise HTTPException(
            status_code=503,
            detail="GPU out of memory. Try a shorter resume or reduce MAX_NEW_TOKENS.",
        )
    except Exception:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Model inference failed")

    # 2. Extract JSON
    parsed, err = extract_json(raw)
    if parsed is None:
        logger.warning("Unparseable output: %s | raw=%.200s", err, raw)
        raise HTTPException(
            status_code=422,
            detail=f"Model did not return valid JSON ({err})",
        )

    # 3. Validate against the schema
    try:
        validated = ParsedResume(**parsed)
    except ValidationError as e:
        logger.warning("Schema validation failed: %s", e)
        raise HTTPException(
            status_code=422,
            detail=f"Model output did not conform to schema: {e.error_count()} error(s)",
        )

    # 4. Groundedness check (hallucination signal, non-fatal)
    warnings = groundedness_warnings(parsed, req.resume_text)
    if warnings:
        logger.info("Groundedness warnings: %d", len(warnings))

    return ParseResponse(
        data=validated,
        warnings=warnings,
        latency_ms=int((time.time() - started) * 1000),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
