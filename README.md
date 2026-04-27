# voice

A real-time voice assistant built as a streaming pipeline. WebSockets, latency
budgeting, four tiers of graceful degradation. STT → LLM → TTS, fully overlapped,
target time-to-first-audio around 600 ms.

made by *aarush*

---

## What's in it

```
voice/
├── backend/
│   ├── main.py          FastAPI app, single duplex /ws endpoint
│   ├── pipeline.py      orchestrator: STT → LLM → TTS, cancellation, events
│   ├── stt.py           Groq Whisper (batch but fast)
│   ├── llm.py           Groq chat with token streaming
│   ├── tts.py           Cartesia WebSocket streaming, sentence-buffered
│   ├── degradation.py   tier tracking + circuit breaking
│   └── config.py        env loader
├── frontend/
│   ├── index.html       semantic skeleton
│   ├── app.js           WS client, MediaRecorder, VAD, PCM playback
│   └── styles.css       dark control-room aesthetic
├── requirements.txt
├── .env.example
└── run.sh               one-command bootstrap
```

## Setup

You need API keys for **Groq** (free tier, fast) and **Cartesia** (free tier, fastest TTS available). Get them at:

- https://console.groq.com/keys
- https://play.cartesia.ai/keys

Then:

```bash
cp .env.example .env
# edit .env with your keys
./run.sh
```

The first run creates a venv, installs deps, and exits so you can fill in `.env`. The second run starts the server on http://127.0.0.1:8000.

Open the URL in Chrome or Safari, grant mic permission, hold the button to speak. Toggle hands-free for full-duplex with VAD-driven turn-taking.

## Architecture

Single duplex WebSocket. Two flavours of frame: binary (audio) and JSON (control + text). Strict ordering on one channel — splitting them invites races where `audio_end` lands before the last audio chunk.

**Client → server**

| message                                           | meaning                          |
|---------------------------------------------------|----------------------------------|
| binary frames                                     | webm/Opus mic chunks (250 ms)    |
| `{type: "start"}`                                 | begin a turn, reset audio buffer |
| `{type: "end"}`                                   | user finished — kick off STT     |
| `{type: "interrupt"}`                             | barge-in — cancel in-flight turn |
| `{type: "text", text: "..."}`                     | tier-3 text-fallback input       |

**Server → client**

| message                                              | meaning                       |
|------------------------------------------------------|-------------------------------|
| `{type: "ready", sample_rate_out}`                   | session opened                |
| `{type: "final_transcript", text}`                   | user input confirmed          |
| `{type: "assistant_token", text}`                    | LLM token (for live caption)  |
| binary frames                                        | TTS PCM s16le @ sample_rate_out |
| `{type: "audio_end", reason, text}`                  | done speaking                 |
| `{type: "tier_change", tier, name}`                  | degraded mode entered/exited  |
| `{type: "metric", ttfa_ms, stt_ms, llm_ttft_ms}`     | latency report after first audio |
| `{type: "error", code, detail}`                      | something failed              |

### Latency budget

```
0ms   ─── user stops talking
0–150 ─── VAD trailing-silence wait
0–220 ─── STT finalizes (Groq Whisper, ~200ms)
220+  ─── LLM kicks off
~330  ─── first LLM token (Groq TTFT ~110ms)
~330+ ─── TTS streams sentence-by-sentence
~600  ─── first audio chunk reaches user (TTFA)
```

The pipeline is set up so each downstream stage starts the moment the upstream
has its first piece of useful output, not when it finishes. That overlap is
where the 500 ms savings versus naïve serial come from.

### Graceful degradation

| Tier | Trigger                                 | Behaviour                                              |
|------|-----------------------------------------|--------------------------------------------------------|
| 1    | happy path                              | full duplex, mic stays open during playback, barge-in  |
| 2    | TTS failures or measured packet loss    | half-duplex (caller mutes mic during playback)         |
| 3    | STT failures                            | text input box appears in the controls                 |
| 4    | LLM first-token timeouts                | canned reply through TTS while retrying async          |

Tier transitions are flags wrapped around the same code path, not parallel
implementations. The `Degradation` class accumulates per-service failure counts
and the pipeline checks them before each turn.

## Customisation

- **Voice**: pick a different `TTS_VOICE_ID` from the Cartesia dashboard.
- **Personality**: edit `SYSTEM_PROMPT` in `.env`.
- **Speed vs. quality**: swap `LLM_MODEL` between `llama-3.3-70b-versatile` (better answers) and `llama-3.1-8b-instant` (faster).
- **Sensitivity**: tune VAD thresholds in `frontend/app.js` (`startThreshold`, `endThreshold`, `endFrames`).

## Troubleshooting

- **"mic permission denied"** — Safari sometimes needs the toggle re-clicked after granting. Reload the page.
- **No audio playing** — check the browser console; if you see a sample-rate mismatch, set `SAMPLE_RATE_OUT` in `.env` to match what AudioContext gives you (Safari is picky and sometimes overrides).
- **Cartesia 401** — check `CARTESIA_VERSION` matches your account's API version (it can be set in `.env`).
- **High TTFA (>1s)** — Groq cold starts can spike latency for the first request after a quiet period. Make a warmup request on app start if this matters for demos.
- **Hands-free triggers on background noise** — raise `startThreshold` in `app.js`. The default is tuned for a quiet room.

## What this is not

A production deployment. There's no auth, no horizontal scaling, no observability beyond logs, no rate limiting. The shape of the code is production-ish — typed, async, with proper cancellation — but you'd add the rest before exposing it to the internet.

