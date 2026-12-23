"""Configuration for the Icarus SLM + Simulacra persistent host."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse


def _default_split_cache() -> bool:
    """Enable llama.cpp prefix reuse by default for local endpoints only."""
    override = os.environ.get("ICARUS_SPLIT_CACHE")
    if override is not None:
        return override == "1"
    base_url = os.environ.get("ICARUS_SLM_BASE_URL", "http://127.0.0.1:8080/v1")
    return (urlparse(base_url).hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def default_simulacra_path() -> Path:
    env = os.environ.get("SIMULACRA_PATH")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "Simulacra").resolve()


@dataclass
class IcarusConfig:
    simulacra_path: Path = field(default_factory=default_simulacra_path)
    slm_base_url: str = field(
        default_factory=lambda: os.environ.get("ICARUS_SLM_BASE_URL", "http://127.0.0.1:8080/v1")
    )
    slm_model: str = field(
        default_factory=lambda: os.environ.get("ICARUS_SLM_MODEL", "icarus-ministral-3b")
    )
    slm_api_key: str = field(
        default_factory=lambda: os.environ.get("ICARUS_SLM_API_KEY")
        or os.environ.get("XAI_API_KEY", "")
    )
    temperature: float = field(
        default_factory=lambda: float(os.environ.get("ICARUS_TEMPERATURE", "0.7"))
    )
    frequency_penalty: float = field(
        default_factory=lambda: float(os.environ.get("ICARUS_FREQUENCY_PENALTY", "0.4"))
    )
    presence_penalty: float = field(
        default_factory=lambda: float(os.environ.get("ICARUS_PRESENCE_PENALTY", "0.4"))
    )
    dry_multiplier: float = field(
        default_factory=lambda: float(os.environ.get("ICARUS_DRY_MULTIPLIER", "0.5"))
    )
    dry_allowed_length: int = field(
        default_factory=lambda: int(os.environ.get("ICARUS_DRY_ALLOWED_LENGTH", "6"))
    )
    dry_base: Optional[float] = field(
        default_factory=lambda: float(os.environ["ICARUS_DRY_BASE"]) if "ICARUS_DRY_BASE" in os.environ else None
    )
    top_k: Optional[int] = field(
        default_factory=lambda: int(os.environ["ICARUS_TOP_K"]) if "ICARUS_TOP_K" in os.environ else None
    )
    top_p: Optional[float] = field(
        default_factory=lambda: float(os.environ["ICARUS_TOP_P"]) if "ICARUS_TOP_P" in os.environ else None
    )
    repeat_penalty: Optional[float] = field(
        default_factory=lambda: float(os.environ["ICARUS_REPEAT_PENALTY"]) if "ICARUS_REPEAT_PENALTY" in os.environ else None
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.environ.get("ICARUS_MAX_TOKENS", "1536"))
    )
    timeout_seconds: float = field(
        default_factory=lambda: float(os.environ.get("ICARUS_TIMEOUT_SECONDS", "120"))
    )
    compact_request: bool = field(
        default_factory=lambda: os.environ.get("ICARUS_COMPACT_REQUEST", "1") != "0"
    )
    split_cache: bool = field(
        default_factory=_default_split_cache
    )
    streaming: bool = field(
        default_factory=lambda: os.environ.get("ICARUS_STREAMING", "1") != "0"
    )
    use_grammar: bool = field(
        default_factory=lambda: os.environ.get("ICARUS_USE_GRAMMAR", "1") != "0"
    )
    check_repetition: bool = field(
        default_factory=lambda: os.environ.get("ICARUS_CHECK_REPETITION", "0") == "1"
    )
    grammar_path: Optional[Path] = field(
        default_factory=lambda: Path(__file__).resolve().parent / "gbnf" / "golem_decision.gbnf"
    )
    max_retries: int = field(
        default_factory=lambda: int(os.environ.get("ICARUS_MAX_RETRIES", "2"))
    )
