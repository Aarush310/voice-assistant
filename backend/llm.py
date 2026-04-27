"""LLM streaming via Groq. Token-level async iterator."""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import AsyncIterator

from groq import AsyncGroq

from .config import SETTINGS

log = logging.getLogger(__name__)


class LLM:
    """Streaming chat with bounded history. One instance per session."""

    def __init__(self, client: AsyncGroq) -> None:
        self._client = client
        # ring buffer of (role, content) — most recent N turns
        self._history: deque[dict[str, str]] = deque(maxlen=SETTINGS.history_turns * 2)

    def reset(self) -> None:
        self._history.clear()

    async def stream(self, user_text: str) -> AsyncIterator[str]:
        """Yield assistant tokens. Appends both turns to history on success."""
        if not user_text.strip():
            return

        messages = [{"role": "system", "content": SETTINGS.system_prompt}]
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_text})

        completion = await self._client.chat.completions.create(
            model=SETTINGS.llm_model,
            messages=messages,
            stream=True,
            temperature=0.6,
            max_tokens=200,
        )

        full_response: list[str] = []
        first_token_seen = False
        first_token_deadline = SETTINGS.llm_first_token_timeout_ms / 1000

        async def _consume() -> AsyncIterator[str]:
            nonlocal first_token_seen
            async for chunk in completion:
                token = (chunk.choices[0].delta.content or "") if chunk.choices else ""
                if not token:
                    continue
                first_token_seen = True
                full_response.append(token)
                yield token

        # Bound the wait for the first token; subsequent tokens stream freely.
        agen = _consume()
        try:
            first = await asyncio.wait_for(agen.__anext__(), timeout=first_token_deadline)
        except asyncio.TimeoutError:
            log.warning("llm first-token timeout (%dms)", SETTINGS.llm_first_token_timeout_ms)
            raise
        except StopAsyncIteration:
            return

        yield first
        async for token in agen:
            yield token

        # Commit to history only after a successful completion
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": "".join(full_response)})
