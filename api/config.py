"""
Configuration management.

All tunable values come from environment variables with sensible
defaults, so the same code runs on a laptop (4-bit, small max_tokens)
and on a GPU server without edits. Nothing is hardcoded in main.py.
"""

import os
import torch


class Settings:
    # --- Model ---
    BASE_MODEL: str = os.getenv("BASE_MODEL", "Qwen/Qwen3-1.7B")
    ADAPTER_PATH: str = os.getenv("ADAPTER_PATH", "../training/adapter")
    LOAD_ADAPTER: bool = os.getenv("LOAD_ADAPTER", "true").lower() == "true"

    # --- Quantization ---
    # 4-bit lets the model run on a 4GB consumer GPU. Set false on
    # larger hardware to avoid the small precision cost of NF4.
    LOAD_IN_4BIT: bool = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"

    # --- Generation ---
    MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "768"))
    # Greedy decoding: extraction is deterministic, not creative.
    DO_SAMPLE: bool = os.getenv("DO_SAMPLE", "false").lower() == "true"

    # --- Prompting (must match training format exactly) ---
    SYSTEM_PROMPT: str = os.getenv(
        "SYSTEM_PROMPT",
        "You extract structured resume data. Return ONLY valid JSON matching "
        "the schema. Use null for missing fields, [] for missing lists.",
    )
    DEFAULT_INSTRUCTION: str = os.getenv(
        "DEFAULT_INSTRUCTION",
        "Extract structured information from the resume into the given JSON "
        "schema. Use null for missing fields.",
    )
    # Qwen3 emits <think> traces by default, which break strict JSON
    # parsing. Disabled here AND during training — format parity matters.
    ENABLE_THINKING: bool = os.getenv("ENABLE_THINKING", "false").lower() == "true"

    # --- Server ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def DEVICE(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"


settings = Settings()
