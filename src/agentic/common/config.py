"""Configuration loaded from environment variables (and an optional .env file).

Everything has a safe default so the project runs with zero configuration in
OFFLINE mode. Setting GEMINI_API_KEY switches the LLM-backed paths on.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    gemini_model: str
    llm_mode: str  # "gemini" or "offline" (resolved from "auto")
    llm_timeout_s: float
    llm_max_retries: int
    llm_rpm: int  # requests per minute; 0 = no pacing
    log_level: str
    log_format: str  # "pretty" or "json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    mode = os.getenv("LLM_MODE", "auto").strip().lower()
    if mode == "auto":
        mode = "gemini" if key else "offline"
    if mode not in {"gemini", "offline"}:
        raise ValueError(f"LLM_MODE must be auto, gemini or offline (got {mode!r})")
    if mode == "gemini" and not key:
        raise ValueError("LLM_MODE=gemini but GEMINI_API_KEY is not set")
    return Settings(
        gemini_api_key=key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        llm_mode=mode,
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
        llm_rpm=int(os.getenv("LLM_RPM", "10")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        log_format=os.getenv("LOG_FORMAT", "pretty").lower(),
    )
