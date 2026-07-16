<div align="center">

<img src="docs/banner.png" alt="NEXUS — your personal JARVIS for Windows" width="100%" />

# NEXUS

**A real-life JARVIS for your Windows PC — voice-first, bilingual (Hindi + English), local-first, and genuinely agentic.**

Say *"hey jarvis"*, talk over it to interrupt, and it talks back — while controlling your PC,
sending WhatsApp messages, reading your mail, writing code, and remembering who you are.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%2011-0078D6.svg)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#contributing)

[Features](#features) • [How it works](#how-it-works) • [Quickstart](#quickstart) • [Configuration](#configuration) • [Examples](#voice-command-examples) • [Contributing](#contributing)

</div>

---

## Why NEXUS?

Most open-source "JARVIS" projects are a speech-to-text box glued to a chatbot. NEXUS is built
around the four things that actually make an assistant feel real:

1. **Speed** — replies are synthesized sentence-by-sentence, so it starts speaking while the
   rest of the answer is still being generated.
2. **Interruption** — talk over NEXUS mid-sentence and it shuts up and listens (barge-in),
   just like a real conversation.
3. **Proactivity** — it doesn't just answer. It tells you when new email lands, warns you when
   the battery is dying, and greets you with a morning briefing.
4. **Memory** — a layered, human-readable memory (facts, people, session summaries) stored as
   a local Obsidian vault, consolidated automatically in the background.

And it is **resilient by design**: every provider, tool and subsystem is guarded, so one
failure degrades gracefully instead of crashing the assistant.

## Features

### 🎙️ Real-time voice pipeline
- **Wake word** — just say *"Nexus"* (local STT + fuzzy matching, `WAKEWORD_ENGINE=transcribe`),
  or use the neural *"hey jarvis"* detector via [openWakeWord](https://github.com/dscripka/openWakeWord)
  (onnx, near-zero CPU). A short chime confirms NEXUS is listening.
- **Barge-in** — interrupt NEXUS just by speaking; speech cuts within ~50 ms.
- **Conversation window** — after each reply NEXUS keeps listening for a few seconds, so
  follow-ups don't need the wake word again. Say *"bas"* / *"thank you"* to end.
- **Local STT** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (GPU if CUDA is
  available), adaptive noise-floor endpointing, Google STT fallback.
- **Natural voices** — free Microsoft Edge neural voices (great Hindi *and* English), with
  ElevenLabs and offline pyttsx3 fallbacks.

### 🧠 Agentic brain
- **Multi-provider LLM router** with automatic failover and round-robin key rotation:
  Anthropic, Groq, Gemini, GLM (Zhipu/Z.ai), Cerebras, OpenRouter, GitHub Models, NVIDIA NIM,
  and local Ollama. One working key is enough.
- **Tool-calling loop** — the brain keeps calling tools until the task is done, and only the
  tools relevant to your request are offered per call (fast + provider-friendly).
- **150+ tools across 34 modules** — system & app control, file ops, desktop automation,
  vision/OCR, web search & browser automation, WhatsApp, Gmail, Spotify, Notion, weather,
  finance, reminders, document generation (PDF/DOCX/XLSX/PPTX), image generation, a coding
  agent, and more.

### 📣 Proactive engine
- New-email announcements (from + subject, spoken and pushed to Telegram).
- Low-battery warnings at 20% and 10%.
- A once-a-day **morning briefing**: date, weather, unread mail, today's reminders.
- Optional take-a-break nudge after long continuous PC use.

### 📔 Layered persistent memory
- **Facts** (durable preferences), **Entities** (people/places/projects), **Episodes**
  (dated session summaries) and a **daily journal** — all plain Markdown in a local vault you
  can open in [Obsidian](https://obsidian.md/).
- A background **self-learning loop** distils conversations into all three layers
  automatically.

### 🌐 Everywhere you are
- **Web HUD** for live status, **Telegram bot** for remote control and notifications, and a
  **mobile server** so your phone can talk to NEXUS too. All optional, all toggleable.
- **Bilingual to the core** — speak Devanagari Hindi, romanized Hinglish, or English; NEXUS
  detects the language and replies (and speaks) in kind.

## Mission Control HUD

<img src="docs/hud.png" alt="NEXUS Mission Control HUD" width="100%" />

Run `python main.py --hud` (the HUD is opt-in, off by default so a normal
voice-assistant launch never pops a browser tab) and open
`http://127.0.0.1:5000` for a live JARVIS-style mission control: the reactor
core changes colour with NEXUS's state
(listening / thinking / speaking), every tool call and proactive announcement
streams into the activity feed over SSE, the conversation log fills in real
time, and the command bar drives the same agentic brain — including hands-free
*"hey NEXUS"* wake-word support right in the browser (Chrome). Append
`?nomic=1` for mic-less kiosk displays.

## How it works

```
        "hey jarvis"                     ┌────────────────────────────┐
mic ──▶ openWakeWord ──▶ faster-whisper ─▶  Brain (agentic loop)      │
                          (local STT)    │  LLM router ⇄ 150+ tools   │
                                         └──────────────┬─────────────┘
        barge-in ◀── you talk over it                   │ reply
                                                        ▼
speakers ◀── sentence-pipelined TTS (Edge neural voices) ◀─┘

background: proactive watchers (mail/battery/briefing) • self-learning memory loop
```

```
nexus/
├── main.py                 orchestrator + CLI (voice / text / selftest / once)
├── config/settings.py      all tunables & secrets, loaded from .env
├── core/
│   ├── brain.py            agentic tool-calling loop
│   ├── llm.py              multi-provider router with failover + key rotation
│   ├── listener.py         wake word, VAD endpointing, whisper STT, barge-in
│   ├── speaker.py          pipelined, interruptible TTS (edge/elevenlabs/pyttsx3)
│   ├── memory.py           layered Markdown vault (facts/entities/episodes/journal)
│   ├── proactive.py        battery / gmail / briefing / idle watchers
│   └── self_learning.py    background memory consolidation
├── tools/                  34 plug-in tool modules (@tool decorator)
├── integrations/           telegram bot, mobile server
└── ui/                     web HUD
```

## Quickstart

> Requires **Python 3.10 or 3.11** on **Windows 11**.

```powershell
git clone https://github.com/<your-username>/nexus.git
cd nexus

# 1. create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install dependencies
pip install -r requirements.txt

# 3. configure secrets (you only need ONE working LLM key)
copy .env.example .env
notepad .env

# 4. verify the setup (prints tools + providers found, never prints keys)
python main.py --selftest

# 5. run it
python main.py                 # full voice assistant (HUD off by default)
python main.py --hud           # voice assistant + the web Mission Control HUD
python main.py --no-voice      # keyboard text mode
python main.py --once "what's the time"   # one command and exit
```

Optional extras:

- **Tesseract-OCR** for the vision/OCR tools — [install](https://github.com/UB-Mannheim/tesseract/wiki) and add to PATH.
- **NVIDIA CUDA + cuDNN** for GPU Whisper (CPU works fine without it).
- **[Ollama](https://ollama.com)** for fully-local LLM / vision models.
- **ffmpeg** on PATH (only needed if the `soundfile` mp3 decoder is unavailable).

## Configuration

Everything lives in `.env` (see [`.env.example`](.env.example) for the full annotated list).
The highlights:

| Key | Default | What it does |
|---|---|---|
| `NEXUS_USER_NAME` | – | How NEXUS addresses you |
| `TTS_ENGINE` | `edge` | `edge` / `elevenlabs` / `pyttsx3` |
| `EDGE_TTS_VOICE_EN` / `_HI` | Ryan / Madhur | Any voice from `edge-tts --list-voices` |
| `OPENWAKEWORD_MODEL` | `hey_jarvis` | Pretrained wake word (`alexa`, `hey_mycroft`, …) |
| `BARGE_IN` | `true` | Talk over NEXUS to interrupt it |
| `CONVERSE_WINDOW` | `8` | Seconds of wake-word-free follow-up listening |
| `WHISPER_MODEL` | `small` | Try `large-v3-turbo` for accuracy (set `WHISPER_ALLOW_DOWNLOAD=true` once) |
| `PROACTIVE` | `true` | Master switch for the watchers |
| `MORNING_BRIEFING_HOUR` | `8` | When the daily briefing may fire |
| `HOME_CITY` | – | City for the briefing's weather line |

The web HUD is opt-in (`--hud`); Telegram/mobile/proactive can be disabled per-run:
`--no-telegram --no-mobile --no-proactive`.

## Voice command examples

**English**
- "Hey Jarvis, what's the weather in Mumbai?"
- "Open Chrome and search for the latest cricket score."
- "Take a screenshot and send it to Mom on WhatsApp."
- "Remind me to call the bank in 20 minutes."
- "Build me a portfolio website." *(hands off to the coding agent)*

**Hindi / Hinglish**
- "मुंबई का मौसम बताओ।"
- "Chrome kholo aur cricket score search karo."
- "Volume tees par set karo."
- "Mummy ko WhatsApp bhejo ki main late ho jaunga."
- "Bees minute me bank call karne ka reminder lagao."

## Running the tests

The core is covered by a pytest suite (language detection, settings, the TTS
pipeline, layered memory, self-learning consolidation, the brain's tool loop,
proactive watchers, and the HUD's API including its CSRF gate):

```powershell
pip install pytest
python -m pytest
```

All tests are hermetic — no network, no audio, no API keys needed.

## Privacy & security

- **Local-first**: wake word, STT, memory, and journals all run/live on your machine.
- Your `.env`, contacts, memory vault, tokens and faces are **git-ignored by default** —
  check `.gitignore` before you fork and push.
- Secrets are never printed; `--selftest` only reports *presence* of keys.
- Tools that act on the real world (messages, emails, files) run locally under your account —
  review them before enabling automations you don't need.

## Contributing

PRs are welcome! Good first contributions:

- New `@tool` modules (see any file in [`tools/`](tools/) — the pattern is one decorator).
- More wake-word models, voices, or language support.
- New proactive watchers (calendar, downloads folder, price alerts…).
- Linux/macOS support for the platform-specific tools.

Please keep the project's core rule: **every integration must degrade gracefully** — a missing
dependency or dead API can log a warning, but must never crash the assistant.

## License

Released under the [MIT License](LICENSE).

---

<div align="center">
<sub>Built for people who grew up wanting Tony Stark's workshop. ⚡</sub>
</div>
