"""
Graceful degradation tiers, controlled by a single shared state.

Tier 1: full duplex with barge-in (happy path)
Tier 2: half-duplex (mute mic while assistant speaks) — flaky network or load
Tier 3: text fallback (typed input) — STT broken
Tier 4: canned response — LLM cold/dead
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import IntEnum

from .config import SETTINGS

log = logging.getLogger(__name__)


class Tier(IntEnum):
    FULL = 1
    HALF_DUPLEX = 2
    TEXT_FALLBACK = 3
    CANNED = 4


@dataclass
class _ServiceHealth:
    failures: int = 0
    last_failure_at: float = 0.0
    last_success_at: float = field(default_factory=time.time)


class Degradation:
    """Per-session degradation tracker. Cheap, in-memory, stateful."""

    def __init__(self) -> None:
        self._stt = _ServiceHealth()
        self._llm = _ServiceHealth()
        self._tts = _ServiceHealth()
        self._network_loss = 0.0  # 0..1, set externally if you measure it
        self._tier = Tier.FULL

    # ---- recording ----
    def record_stt_failure(self, reason: str) -> None:
        self._stt.failures += 1
        self._stt.last_failure_at = time.time()
        log.warning("stt failure (%d): %s", self._stt.failures, reason)

    def record_llm_failure(self, reason: str) -> None:
        self._llm.failures += 1
        self._llm.last_failure_at = time.time()
        log.warning("llm failure (%d): %s", self._llm.failures, reason)

    def record_tts_failure(self, reason: str) -> None:
        self._tts.failures += 1
        self._tts.last_failure_at = time.time()
        log.warning("tts failure (%d): %s", self._tts.failures, reason)

    def record_stt_success(self) -> None:
        self._stt = _ServiceHealth()

    def record_llm_success(self) -> None:
        self._llm = _ServiceHealth()

    def record_tts_success(self) -> None:
        self._tts = _ServiceHealth()

    def set_network_loss(self, loss: float) -> None:
        self._network_loss = max(0.0, min(1.0, loss))

    # ---- decision ----
    def current(self) -> Tier:
        threshold = SETTINGS.failures_before_degrade
        new_tier = Tier.FULL

        if self._llm.failures >= threshold:
            new_tier = Tier.CANNED
        elif self._stt.failures >= threshold:
            new_tier = Tier.TEXT_FALLBACK
        elif self._tts.failures >= threshold or self._network_loss > 0.05:
            new_tier = Tier.HALF_DUPLEX

        if new_tier != self._tier:
            log.info("tier change: %s -> %s", self._tier.name, new_tier.name)
            self._tier = new_tier
        return self._tier
