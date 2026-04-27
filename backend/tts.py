"""
Text-to-speech via Cartesia's WebSocket streaming API.

Token-streaming TTS works two ways:
  1. Send each token as it arrives  -> jittery prosody
  2. Buffer to sentence boundaries  -> ~1 sentence of latency, natural cadence

We do (2). Cartesia synthesizes a sentence in ~150-250ms; the user has plenty
of audio queued by the time the next sentence arrives.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import ssl
import uuid
from typing import AsyncIterator

import certifi
import websockets
from websockets.exceptions import ConnectionClosed

from .config import SETTINGS

log = logging.getLogger(__name__)

# macOS Python builds don't ship a CA bundle by default. Pin certifi's so
# wss://api.cartesia.ai validates regardless of how Python was installed.
_SSL_CTX = ssl.create_default_context(cafile=certifi.where())

_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|[,;:](?:\s)")


def _split_chunks(text_iter: AsyncIterator[str], min_chars: int = 24):
    """Group LLM tokens into sentence-ish chunks. Yields strings."""

    async def _gen() -> AsyncIterator[str]:
        buf: list[str] = []
        running = ""
        async for token in text_iter:
            buf.append(token)
            running += token
            if len(running) >= min_chars and _SENTENCE_END.search(running):
                yield "".join(buf)
                buf, running = [], ""
        if buf:
            yield "".join(buf)

    return _gen()


class TTS:
    """Cartesia streaming TTS. One WS per utterance."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._url = (
            f"wss://api.cartesia.ai/tts/websocket"
            f"?cartesia_version={SETTINGS.cartesia_version}&api_key={api_key}"
        )

    async def synthesize(
        self,
        text_stream: AsyncIterator[str],
        *,
        sample_rate: int | None = None,
    ) -> AsyncIterator[bytes]:
        """
        Take a stream of LLM tokens, yield raw PCM s16le audio chunks.

        Output is little-endian signed 16-bit PCM at the configured sample rate.
        Caller is responsible for delivering chunks to the client.
        """
        sr = sample_rate or SETTINGS.sample_rate_out
        context_id = str(uuid.uuid4())
        chunks = _split_chunks(text_stream)

        try:
            async with websockets.connect(
                self._url, ssl=_SSL_CTX, max_size=None
            ) as ws:
                first_chunk = True
                async for sentence in chunks:
                    payload = {
                        "context_id": context_id,
                        "model_id": SETTINGS.tts_model,
                        "voice": {"mode": "id", "id": SETTINGS.tts_voice_id},
                        "transcript": sentence,
                        "continue": True,
                        "output_format": {
                            "container": "raw",
                            "encoding": "pcm_s16le",
                            "sample_rate": sr,
                        },
                        "language": "en",
                    }
                    await ws.send(json.dumps(payload))

                    # Drain audio for this sentence until Cartesia signals done.
                    async for audio in self._drain_until_done(ws, context_id):
                        if first_chunk:
                            first_chunk = False
                        yield audio

                # End-of-utterance signal
                await ws.send(
                    json.dumps(
                        {
                            "context_id": context_id,
                            "model_id": SETTINGS.tts_model,
                            "voice": {"mode": "id", "id": SETTINGS.tts_voice_id},
                            "transcript": "",
                            "continue": False,
                            "output_format": {
                                "container": "raw",
                                "encoding": "pcm_s16le",
                                "sample_rate": sr,
                            },
                            "language": "en",
                        }
                    )
                )
                async for audio in self._drain_until_done(ws, context_id):
                    yield audio

        except ConnectionClosed as e:
            log.warning("cartesia ws closed: %s", e)
            raise

    async def _drain_until_done(
        self, ws: websockets.WebSocketClientProtocol, context_id: str
    ) -> AsyncIterator[bytes]:
        """Yield audio bytes from messages tagged with our context_id."""
        while True:
            try:
                raw = await asyncio.wait_for(
                    ws.recv(), timeout=SETTINGS.tts_first_chunk_timeout_ms / 1000 + 5
                )
            except asyncio.TimeoutError:
                log.warning("tts recv timeout")
                raise

            if isinstance(raw, bytes):
                # Cartesia sends JSON text frames, never binary — but guard anyway.
                yield raw
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if msg.get("context_id") != context_id:
                continue

            mtype = msg.get("type")
            if mtype == "chunk":
                yield base64.b64decode(msg["data"])
            elif mtype == "done":
                return
            elif mtype == "error":
                raise RuntimeError(f"cartesia error: {msg.get('error')}")
            # other types (timestamps, flush_done) are ignored