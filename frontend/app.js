// =============================================================
// voice — frontend controller
// WebSocket protocol mirrors backend/main.py:
//   client → server: binary audio frames + JSON {start|end|interrupt|text|ping}
//   server → client: binary PCM chunks + JSON {ready|partial_transcript|
//                    final_transcript|assistant_token|audio_end|tier_change|
//                    metric|error|pong}
// =============================================================

const WS_URL = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";

const STATES = {
  IDLE: "idle",
  LISTENING: "listening",       // hands-free, waiting for speech
  USER_SPEAKING: "listening",   // visually same color; label differs
  THINKING: "thinking",
  SPEAKING: "speaking",
  ERROR: "error",
};

const STATE_LABELS = {
  idle:      "tap to speak",
  listening: "listening",
  thinking:  "thinking",
  speaking:  "speaking",
  error:     "something broke",
};

const TIER_LABELS = {
  1: "full duplex",
  2: "half-duplex",
  3: "text fallback",
  4: "limited mode",
};

// ----- AudioPlayer: schedules raw PCM s16le chunks back-to-back ----------
class AudioPlayer {
  constructor(audioCtx, sampleRate) {
    this.ctx = audioCtx;
    this.sampleRate = sampleRate;
    this.nextStartTime = 0;
    this.activeSources = [];
    this.onStarted = null;
    this.onDrained = null;
    this._drainTimer = null;
  }

  enqueue(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength === 0) return;
    const int16 = new Int16Array(arrayBuffer);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768;

    const buf = this.ctx.createBuffer(1, float32.length, this.sampleRate);
    buf.copyToChannel(float32, 0);

    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);

    const now = this.ctx.currentTime;
    const wasIdle = this.activeSources.length === 0 && this.nextStartTime <= now;
    const startAt = Math.max(now + 0.02, this.nextStartTime);
    src.start(startAt);
    this.nextStartTime = startAt + buf.duration;
    this.activeSources.push(src);

    src.onended = () => {
      this.activeSources = this.activeSources.filter(s => s !== src);
      clearTimeout(this._drainTimer);
      this._drainTimer = setTimeout(() => {
        if (this.activeSources.length === 0) this.onDrained?.();
      }, 60);
    };

    if (wasIdle) this.onStarted?.();
  }

  stopAll() {
    for (const src of this.activeSources) {
      try { src.stop(); } catch (_) { /* already stopped */ }
    }
    this.activeSources = [];
    this.nextStartTime = 0;
  }
}

// ----- VAD: energy-based, drives orb level + speech-start/end events ------
class VAD {
  constructor(stream, audioCtx, { startThreshold = 0.035, endThreshold = 0.018, startFrames = 3, endFrames = 28 } = {}) {
    this.ctx = audioCtx;
    this.startThreshold = startThreshold;
    this.endThreshold = endThreshold;
    this.startFrames = startFrames;
    this.endFrames = endFrames;

    this.source = audioCtx.createMediaStreamSource(stream);
    this.analyser = audioCtx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.analyser.smoothingTimeConstant = 0.4;
    this.source.connect(this.analyser);

    this.buf = new Float32Array(this.analyser.fftSize);
    this.level = 0;
    this.smoothed = 0;
    this.speaking = false;
    this.aboveCount = 0;
    this.belowCount = 0;

    this.onSpeechStart = null;
    this.onSpeechEnd = null;
    this.onLevel = null;

    this._enabled = true;        // accept onSpeechStart/End callbacks
    this._raf = null;
    this._tick = this._tick.bind(this);
  }

  start() { if (!this._raf) this._tick(); }
  stop()  { if (this._raf) cancelAnimationFrame(this._raf); this._raf = null; }

  setEnabled(b) { this._enabled = b; if (!b) { this.aboveCount = 0; this.belowCount = 0; } }

  _tick() {
    this.analyser.getFloatTimeDomainData(this.buf);
    let sum = 0;
    for (let i = 0; i < this.buf.length; i++) sum += this.buf[i] * this.buf[i];
    const rms = Math.sqrt(sum / this.buf.length);

    this.smoothed = this.smoothed * 0.82 + rms * 0.18;
    this.level = Math.min(1, this.smoothed * 5);
    this.onLevel?.(this.level);

    if (this._enabled) {
      if (!this.speaking && rms > this.startThreshold) {
        this.aboveCount++;
        this.belowCount = 0;
        if (this.aboveCount >= this.startFrames) {
          this.speaking = true;
          this.onSpeechStart?.();
        }
      } else if (this.speaking && rms < this.endThreshold) {
        this.belowCount++;
        if (this.belowCount >= this.endFrames) {
          this.speaking = false;
          this.belowCount = 0;
          this.onSpeechEnd?.();
        }
      } else {
        if (rms > this.endThreshold) this.belowCount = 0;
        if (rms < this.startThreshold) this.aboveCount = 0;
      }
    }

    this._raf = requestAnimationFrame(this._tick);
  }
}

// ----- VoiceClient: ties everything together ----------------------------
class VoiceClient {
  constructor() {
    this.ws = null;
    this.audioCtx = null;
    this.stream = null;
    this.recorder = null;
    this.vad = null;
    this.player = null;

    this.state = STATES.IDLE;
    this.tier = 1;
    this.handsFree = false;
    this.recording = false;
    this.canSpeak = false;     // mic ready
    this.sampleRateOut = 22050;

    this.dom = {
      body: document.body,
      orb: document.querySelector(".orb"),
      stateLabel: document.getElementById("state-label"),
      tierLabel: document.getElementById("tier-label"),
      userSaid: document.getElementById("user-said"),
      assistantSaid: document.getElementById("assistant-said"),
      assistantLine: document.getElementById("assistant-line"),
      ptt: document.getElementById("btn-ptt"),
      handsFreeInput: document.getElementById("handsfree"),
      textFallback: document.getElementById("text-fallback"),
      textInput: document.getElementById("text-input"),
      mTtfa: document.getElementById("m-ttfa"),
      mStt:  document.getElementById("m-stt"),
      mLlm:  document.getElementById("m-llm"),
    };

    this._bindUI();
    this._connectWS();
  }

  // --- UI wiring ---------------------------------------------------------
  _bindUI() {
    const ptt = this.dom.ptt;
    const press = async (e) => {
      e.preventDefault();
      if (this.handsFree) return;
      await this._ensureAudio();
      if (!this.canSpeak) return;
      ptt.dataset.active = "true";
      this._startTurn();
    };
    const release = (e) => {
      e.preventDefault();
      if (this.handsFree) return;
      if (ptt.dataset.active !== "true") return;
      ptt.dataset.active = "false";
      this._endTurn();
    };
    ptt.addEventListener("mousedown", press);
    ptt.addEventListener("touchstart", press, { passive: false });
    ptt.addEventListener("mouseup", release);
    ptt.addEventListener("mouseleave", release);
    ptt.addEventListener("touchend", release);
    ptt.addEventListener("touchcancel", release);

    this.dom.handsFreeInput.addEventListener("change", async (e) => {
      this.handsFree = e.target.checked;
      if (this.handsFree) {
        await this._ensureAudio();
        if (!this.canSpeak) { e.target.checked = false; this.handsFree = false; return; }
        this.dom.ptt.style.display = "none";
        this._setState(STATES.LISTENING);
        this.vad?.setEnabled(true);
      } else {
        this.dom.ptt.style.display = "";
        this._setState(STATES.IDLE);
        if (this.recording) this._endTurn();
      }
    });

    this.dom.textFallback.addEventListener("submit", (e) => {
      e.preventDefault();
      const text = this.dom.textInput.value.trim();
      if (!text || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      this.ws.send(JSON.stringify({ type: "text", text }));
      this._setUserText(text);
      this._setAssistantText("");
      this._setState(STATES.THINKING);
      this.dom.textInput.value = "";
    });
  }

  // --- audio init (lazy, gated on first user gesture) --------------------
  async _ensureAudio() {
    if (this.canSpeak) {
      if (this.audioCtx.state === "suspended") await this.audioCtx.resume();
      return;
    }
    try {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: this.sampleRateOut });
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      this.player = new AudioPlayer(this.audioCtx, this.sampleRateOut);
      this.player.onStarted = () => this._setState(STATES.SPEAKING);
      this.player.onDrained = () => {
        // back to idle/listening when audio queue empties
        if (this.state === STATES.SPEAKING) {
          this._setState(this.handsFree ? STATES.LISTENING : STATES.IDLE);
        }
      };

      this.vad = new VAD(this.stream, this.audioCtx);
      this.vad.onLevel = (l) => this.dom.orb.style.setProperty("--level", l.toFixed(3));
      this.vad.onSpeechStart = () => {
        if (this.state === STATES.SPEAKING) {
          // barge-in
          this._interrupt();
          this._startTurn();
        } else if (this.handsFree && (this.state === STATES.LISTENING || this.state === STATES.IDLE)) {
          this._startTurn();
        }
      };
      this.vad.onSpeechEnd = () => {
        if (this.handsFree && this.recording) this._endTurn();
      };
      this.vad.start();
      this.vad.setEnabled(this.handsFree);

      this.canSpeak = true;
    } catch (err) {
      console.warn("mic unavailable:", err);
      this._setState(STATES.ERROR);
      this.dom.stateLabel.textContent = "mic permission denied";
    }
  }

  // --- turn lifecycle ----------------------------------------------------
  _startTurn() {
    if (this.recording) return;
    if (this.state === STATES.SPEAKING) this._interrupt();
    this.recording = true;
    this._setUserText("");
    this._setAssistantText("");

    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "start" }));
    }

    const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : (MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4");

    this.recorder = new MediaRecorder(this.stream, { mimeType: mime, audioBitsPerSecond: 32000 });
    this.recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0 && this.ws?.readyState === WebSocket.OPEN) {
        e.data.arrayBuffer().then(buf => {
          if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(buf);
        });
      }
    };
    this.recorder.start(250);
    this._setState(this.handsFree ? STATES.LISTENING : STATES.LISTENING);
    this.dom.stateLabel.textContent = "listening";
  }

  _endTurn() {
    if (!this.recording) return;
    this.recording = false;
    try { this.recorder?.requestData(); } catch (_) {}
    try { this.recorder?.stop(); } catch (_) {}
    this.recorder = null;

    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "end" }));
    }
    this._setState(STATES.THINKING);
  }

  _interrupt() {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "interrupt" }));
    }
    this.player?.stopAll();
  }

  // --- WS lifecycle ------------------------------------------------------
  _connectWS() {
    this.ws = new WebSocket(WS_URL);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      console.info("ws open");
    };
    this.ws.onclose = () => {
      console.warn("ws closed; reconnecting in 1.5s");
      setTimeout(() => this._connectWS(), 1500);
    };
    this.ws.onerror = (e) => {
      console.warn("ws error", e);
    };
    this.ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        this.player?.enqueue(ev.data);
        return;
      }
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      this._onServerMessage(msg);
    };
  }

  _onServerMessage(msg) {
    switch (msg.type) {
      case "ready":
        if (msg.sample_rate_out) this.sampleRateOut = msg.sample_rate_out;
        break;
      case "partial_transcript":
        this._setUserText(msg.text || "");
        break;
      case "final_transcript":
        this._setUserText(msg.text || "");
        break;
      case "assistant_token":
        this._appendAssistantText(msg.text || "");
        break;
      case "audio_end":
        // actual playback-end is detected by the AudioPlayer drain callback
        break;
      case "tier_change":
        this._setTier(msg.tier || 1);
        break;
      case "metric":
        this._updateMetrics(msg);
        break;
      case "error":
        console.warn("server error:", msg);
        if (msg.code === "empty_transcript") {
          // common, recoverable — just reset
          this._setState(this.handsFree ? STATES.LISTENING : STATES.IDLE);
        } else {
          this._setState(STATES.ERROR);
          setTimeout(() => this._setState(this.handsFree ? STATES.LISTENING : STATES.IDLE), 1200);
        }
        break;
    }
  }

  // --- state + DOM helpers ----------------------------------------------
  _setState(state) {
    this.state = state;
    this.dom.body.dataset.state = state;
    this.dom.stateLabel.textContent = STATE_LABELS[state] || state;
  }

  _setTier(tier) {
    this.tier = tier;
    this.dom.body.dataset.tier = String(tier);
    this.dom.tierLabel.textContent = TIER_LABELS[tier] || "unknown";
    // tier 3: surface the text input
    this.dom.textFallback.hidden = tier !== 3;
  }

  _setUserText(t) {
    this.dom.userSaid.textContent = t;
  }

  _setAssistantText(t) {
    this.dom.assistantSaid.textContent = t;
    this.dom.assistantSaid.classList.toggle("cursor", t.length > 0);
  }

  _appendAssistantText(token) {
    this.dom.assistantSaid.textContent += token;
    if (!this.dom.assistantSaid.classList.contains("cursor")) {
      this.dom.assistantSaid.classList.add("cursor");
    }
  }

  _updateMetrics({ ttfa_ms, stt_ms, llm_ttft_ms }) {
    if (typeof ttfa_ms === "number") this._flashMetric("mTtfa", ttfa_ms);
    if (typeof stt_ms === "number")  this._flashMetric("mStt",  stt_ms);
    if (typeof llm_ttft_ms === "number") this._flashMetric("mLlm", llm_ttft_ms);
  }

  _flashMetric(key, value) {
    const el = this.dom[key];
    el.textContent = String(Math.round(value));
    el.parentElement.classList.add("flash");
    setTimeout(() => el.parentElement.classList.remove("flash"), 1200);
  }
}

// ----- bootstrap --------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {
  new VoiceClient();
});
