"""Icarus: SLM host binding and persistent loop for Simulacra / Golem."""

from .config import IcarusConfig
from .decision import build_messages, compact_request, parse_decision
from .slm_client import OpenAICompatibleSLMClient

__all__ = [
    "IcarusConfig",
    "OpenAICompatibleSLMClient",
    "build_messages",
    "compact_request",
    "parse_decision",
]
