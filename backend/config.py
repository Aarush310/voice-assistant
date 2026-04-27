"""Configuration loaded from environment. One source of truth."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Final

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str | None = None, *, required: bool = False) -> str:
    val = os.getenv(key, default)
    if required and not val:
        raise RuntimeError(f"missing required env var: {key}")
    return val or ""


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw else default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # Service keys
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", required=True))
    cartesia_api_key: str = field(default_factory=lambda: _env("CARTESIA_API_KEY", required=True))

    # Models
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "whisper-large-v3-turbo"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "llama-3.3-70b-versatile"))
    tts_model: str = field(default_factory=lambda: _env("TTS_MODEL", "sonic-2"))
    tts_voice_id: str = field(
        default_factory=lambda: _env("TTS_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")
    )
    cartesia_version: str = field(default_factory=lambda: _env("CARTESIA_VERSION", "2024-11-13"))

    # System prompt
    system_prompt: str = field(
        default_factory=lambda: _env(
            "SYSTEM_PROMPT",
            "You are a concise, helpful voice assistant. Reply in one or two short sentences. "
            "Use plain text — no markdown, lists, or symbols a TTS would mispronounce. "
            "If asked something you don't know, say so briefly.",
        )
    )

    # Audio
    sample_rate_in: int = field(default_factory=lambda: _env_int("SAMPLE_RATE_IN", 16000))
    sample_rate_out: int = field(default_factory=lambda: _env_int("SAMPLE_RATE_OUT", 22050))

    # Degradation thresholds (ms / counts)
    llm_first_token_timeout_ms: int = field(
        default_factory=lambda: _env_int("LLM_FIRST_TOKEN_TIMEOUT_MS", 1500)
    )
    stt_timeout_ms: int = field(default_factory=lambda: _env_int("STT_TIMEOUT_MS", 3000))
    tts_first_chunk_timeout_ms: int = field(
        default_factory=lambda: _env_int("TTS_FIRST_CHUNK_TIMEOUT_MS", 1500)
    )
    failures_before_degrade: int = field(
        default_factory=lambda: _env_int("FAILURES_BEFORE_DEGRADE", 2)
    )

    # Conversation
    history_turns: int = field(default_factory=lambda: _env_int("HISTORY_TURNS", 8))

    # Server
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))


SETTINGS: Final = Settings()
