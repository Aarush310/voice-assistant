"""
Speech-to-text via Groq Whisper.

Groq Whisper is batch (not true streaming) but ~200-400ms for short clips.
We buffer the user's whole utterance, then transcribe once on endpoint.
"""
from __future__ import annotations

import asyncio
import io
import logging

from groq import AsyncGroq

from .config import SETTINGS

log = logging.getLogger(__name__)


class STT:
    """Wraps Groq Whisper. Owns no buffer state — caller passes the audio."""

    def __init__(self, client: AsyncGroq) -> None:
        self._client = client

    async def transcribe(self, audio_bytes: bytes, *, mime: str = "audio/webm") -> str:
        """Transcribe a complete utterance. Raises on timeout or API error."""
        if not audio_bytes:
            return ""

        # Groq's SDK takes a (filename, bytes) tuple. The extension matters
        # because the API uses it to pick a decoder.
        ext = "webm" if "webm" in mime else "wav"
        file_tuple = (f"audio.{ext}", io.BytesIO(audio_bytes), mime)

        try:
            result = await asyncio.wait_for(
                self._client.audio.transcriptions.create(
                    file=file_tuple,
                    model=SETTINGS.stt_model,
                    response_format="text",
                    language="en",
                ),
                timeout=SETTINGS.stt_timeout_ms / 1000,
            )
        except asyncio.TimeoutError:
            log.warning("stt timed out after %dms", SETTINGS.stt_timeout_ms)
            raise

        # response_format=text returns a plain string in the SDK
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return (text or "").strip()
