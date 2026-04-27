"""
FastAPI server.

Single duplex WebSocket at /ws. Strict ordering on a single channel:
  - binary frames = audio (client→server: mic input; server→client: TTS PCM)
  - text frames   = JSON control messages
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import AsyncGroq

from .config import SETTINGS
from .pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.groq = AsyncGroq(api_key=SETTINGS.groq_api_key)
    log.info("started — http://%s:%d", SETTINGS.host, SETTINGS.port)
    yield
    await app.state.groq.close()


app = FastAPI(lifespan=lifespan, title="voice")

# Static frontend
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    pipeline = Pipeline(ws.app.state.groq, SETTINGS.cartesia_api_key)

    sender_task = asyncio.create_task(_sender(ws, pipeline))
    try:
        await _receiver(ws, pipeline)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("ws receiver crashed")
    finally:
        await pipeline.close()
        sender_task.cancel()
        try:
            await sender_task
        except (asyncio.CancelledError, Exception):
            pass


async def _receiver(ws: WebSocket, pipeline: Pipeline) -> None:
    """Read client messages and drive the pipeline."""
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return

        if "bytes" in msg and msg["bytes"] is not None:
            pipeline.append_audio(msg["bytes"])
            continue

        text = msg.get("text")
        if not text:
            continue

        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            log.warning("bad json from client: %s", text[:200])
            continue

        kind = payload.get("type")
        if kind == "start":
            pipeline.reset_buffer()
        elif kind == "end":
            await pipeline.end_of_speech()
        elif kind == "interrupt":
            await pipeline.interrupt()
        elif kind == "text":
            content = payload.get("text", "")
            await pipeline.send_text(content)
        elif kind == "ping":
            await ws.send_json({"type": "pong"})
        else:
            log.info("unknown client message: %s", kind)


async def _sender(ws: WebSocket, pipeline: Pipeline) -> None:
    """Forward pipeline events to the client."""
    try:
        await ws.send_json({"type": "ready", "sample_rate_out": SETTINGS.sample_rate_out})
        async for evt in pipeline.events():
            if evt.type == "audio_chunk" and isinstance(evt.data, (bytes, bytearray)):
                await ws.send_bytes(bytes(evt.data))
            else:
                payload = {"type": evt.type, **(evt.data if isinstance(evt.data, dict) else {})}
                await ws.send_json(payload)
    except Exception as e:
        log.warning("sender stopped: %s", e)


def main() -> None:
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=SETTINGS.host,
        port=SETTINGS.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
