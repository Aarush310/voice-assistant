"""
Pipeline orchestrator.

Owns the per-session state (STT buffer, LLM history, in-flight task) and
exposes a small surface to the WebSocket layer:

    pipeline.append_audio(chunk)       # client → server, while user speaking
    pipeline.end_of_speech()           # client → server, on VAD endpoint
    pipeline.send_text(text)           # for tier-3 text fallback
    pipeline.interrupt()               # user barged in
    async for event in pipeline.events():  # server → client stream
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal

from groq import AsyncGroq

from .config import SETTINGS
from .degradation import Degradation, Tier
from .llm import LLM
from .stt import STT
from .tts import TTS

log = logging.getLogger(__name__)

EventType = Literal[
    "partial_transcript",
    "final_transcript",
    "assistant_token",
    "audio_chunk",
    "audio_end",
    "tier_change",
    "metric",
    "error",
    "ready",
]


@dataclass
class Event:
    type: EventType
    data: dict | bytes = field(default_factory=dict)


_CANNED_REPLY = "Sorry, give me a moment — I'm having trouble reaching the model."


class Pipeline:
    def __init__(self, groq: AsyncGroq, cartesia_key: str) -> None:
        self._stt = STT(groq)
        self._llm = LLM(groq)
        self._tts = TTS(cartesia_key)
        self._degradation = Degradation()

        self._audio_buf = bytearray()
        self._audio_mime = "audio/webm"
        self._events: asyncio.Queue[Event | None] = asyncio.Queue(maxsize=64)
        self._turn_task: asyncio.Task | None = None
        self._closed = False

    # ----- public API used by the WS layer -----

    def append_audio(self, chunk: bytes, mime: str = "audio/webm") -> None:
        self._audio_buf.extend(chunk)
        self._audio_mime = mime

    def reset_buffer(self) -> None:
        self._audio_buf = bytearray()

    async def end_of_speech(self) -> None:
        """User stopped talking. Kick off STT → LLM → TTS."""
        if self._turn_task and not self._turn_task.done():
            log.info("end_of_speech while turn in flight; cancelling previous")
            self._turn_task.cancel()

        audio = bytes(self._audio_buf)
        self.reset_buffer()
        self._turn_task = asyncio.create_task(self._run_turn_audio(audio))

    async def send_text(self, text: str) -> None:
        """Tier-3 fallback: skip STT, drive LLM directly."""
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._turn_task = asyncio.create_task(self._run_turn_text(text))

    async def interrupt(self) -> None:
        """Barge-in: cancel whatever is in flight."""
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
            try:
                await self._turn_task
            except (asyncio.CancelledError, Exception):
                pass
        await self._emit("audio_end", {"reason": "interrupted"})

    async def events(self) -> AsyncIterator[Event]:
        """Consume server-to-client events. Ends when the session closes."""
        while True:
            evt = await self._events.get()
            if evt is None:
                return
            yield evt

    async def close(self) -> None:
        self._closed = True
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        await self._events.put(None)

    # ----- internals -----

    async def _emit(self, etype: EventType, data: dict | bytes) -> None:
        if self._closed:
            return
        try:
            self._events.put_nowait(Event(etype, data))
        except asyncio.QueueFull:
            log.warning("event queue full, dropping %s", etype)

    async def _run_turn_audio(self, audio: bytes) -> None:
        t_start = time.perf_counter()
        try:
            transcript = await self._transcribe(audio)
            t_stt = time.perf_counter()
            if not transcript:
                await self._emit("error", {"code": "empty_transcript"})
                return
            await self._emit("final_transcript", {"text": transcript})
            await self._run_response(transcript, t_start=t_start, t_stt=t_stt)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn failed")
            await self._emit("error", {"code": "turn_failed", "detail": str(e)})

    async def _run_turn_text(self, text: str) -> None:
        t_start = time.perf_counter()
        await self._emit("final_transcript", {"text": text})
        await self._run_response(text, t_start=t_start, t_stt=t_start)

    async def _transcribe(self, audio: bytes) -> str:
        try:
            text = await self._stt.transcribe(audio, mime=self._audio_mime)
            self._degradation.record_stt_success()
            await self._emit_tier_if_changed()
            return text
        except Exception as e:
            self._degradation.record_stt_failure(str(e))
            await self._emit_tier_if_changed()
            raise

    async def _run_response(self, user_text: str, *, t_start: float, t_stt: float) -> None:
        tier = self._degradation.current()

        # Tier 4: skip the LLM entirely
        if tier == Tier.CANNED:
            await self._speak_canned(_CANNED_REPLY, t_start=t_start)
            return

        # Token stream (with first-token timeout). Re-yields tokens for both
        # the assistant_token events AND the TTS pipeline.
        first_token_time: float | None = None
        full_text: list[str] = []

        async def _token_stream():
            nonlocal first_token_time
            try:
                async for tok in self._llm.stream(user_text):
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    full_text.append(tok)
                    await self._emit("assistant_token", {"text": tok})
                    yield tok
                self._degradation.record_llm_success()
            except Exception as e:
                self._degradation.record_llm_failure(str(e))
                await self._emit_tier_if_changed()
                raise

        # Pipe LLM tokens into TTS, forward audio chunks
        first_audio_time: float | None = None
        try:
            async for chunk in self._tts.synthesize(_token_stream()):
                if first_audio_time is None:
                    first_audio_time = time.perf_counter()
                    await self._emit(
                        "metric",
                        {
                            "stt_ms": int((t_stt - t_start) * 1000),
                            "llm_ttft_ms": int(((first_token_time or t_stt) - t_stt) * 1000),
                            "ttfa_ms": int((first_audio_time - t_start) * 1000),
                        },
                    )
                await self._emit("audio_chunk", chunk)
            self._degradation.record_tts_success()
        except Exception as e:
            self._degradation.record_tts_failure(str(e))
            await self._emit_tier_if_changed()
            # Fall through to canned reply if TTS dies mid-utterance
            if first_audio_time is None:
                await self._speak_canned(_CANNED_REPLY, t_start=t_start)
                return

        await self._emit("audio_end", {"reason": "complete", "text": "".join(full_text)})
        await self._emit_tier_if_changed()

    async def _speak_canned(self, text: str, *, t_start: float) -> None:
        """Tier-4 canned reply through TTS (or text-only if TTS is also out)."""
        await self._emit("assistant_token", {"text": text})
        try:

            async def _one_shot():
                yield text

            t_first = None
            async for chunk in self._tts.synthesize(_one_shot()):
                if t_first is None:
                    t_first = time.perf_counter()
                    await self._emit(
                        "metric",
                        {"ttfa_ms": int((t_first - t_start) * 1000), "canned": True},
                    )
                await self._emit("audio_chunk", chunk)
        except Exception as e:
            log.warning("canned tts failed too: %s", e)
        await self._emit("audio_end", {"reason": "canned", "text": text})

    async def _emit_tier_if_changed(self) -> None:
        tier = self._degradation.current()
        await self._emit("tier_change", {"tier": int(tier), "name": tier.name})
