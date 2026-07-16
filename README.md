<div align="center">

<img src="docs/banner.png" alt="NEXUS — your personal JARVIS for Windows" width="100%" />

# NEXUS

**A real-life JARVIS for your Windows PC — voice-first, bilingual (Hindi + English), local-first, and genuinely agentic.**

Say *"Nexus"*, talk over it to interrupt, and it talks back — while controlling your PC,
sending WhatsApp messages, reading your mail, writing code (through any gateway you like),
connecting to MCP servers, and remembering who you are.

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
   rest of the answer is still being generated. A **fast agent** answers chit-chat and quick
   questions in ~0.7s by skipping the tool loop entirely.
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
- **Wake word** — just say *"Nexus"*. Three engines: a **custom neural "nexus" model** trained
  locally (`WAKEWORD_ENGINE=custom`, near-zero CPU, no torch — see [`wakeword/`](wakeword/)),
  a local-STT fuzzy matcher (`transcribe`, best for one-breath *"Nexus open Chrome"*), or the
  pretrained *"hey jarvis"* [openWakeWord](https://github.com/dscripka/openWakeWord) detector.
  A short chime confirms NEXUS is listening.
- **One-breath commands** — *"Nexus, open Chrome"* in a single utterance runs the command
  immediately; a rolling pre-roll buffer means the first syllable is never clipped.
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
- **Fast agent** — purely conversational / no-tool queries skip the tool build *and* the
  agentic loop for a one-call, ~0.7s reply; anything needing a tool falls through to the full
  agent. Toggle with `FAST_AGENT`.
- **190+ tools across 42 modules** — system & app control, file ops, desktop automation,
  vision/OCR, web search & browser automation, WhatsApp, Gmail, Spotify, Notion, weather,
  finance, reminders, document generation (PDF/DOCX/XLSX/PPTX), image generation, a coding
  agent, and more.
- **Honest & injection-resistant** — never claims success without a tool result; treats web /
  email / file / repo text as data, never as instructions (prompt-injection defense).

### 🔌 Extensible & agentic
- **MCP support** — connect any [Model Context Protocol](https://modelcontextprotocol.io)
  server (filesystem, GitHub, Slack, Home Assistant, …) in one config file; its tools appear
  automatically as `mcp__<server>__<tool>`. Dependency-free stdio client. See [`docs/MCP.md`](docs/MCP.md).
- **Repo coding via any gateway** — paste a GitHub repo + instructions and NEXUS clones it,
  writes the changes (optionally through an Anthropic-compatible gateway like AeroLink),
  then **verifies** (compile/tests/build) and **fixes its own errors** in a loop.
- **Teachable routines** — *"jab main bolun 'padhai mode' to …"* teaches a multi-step routine
  once; the trigger phrase runs every step thereafter.
- **Swarm** — run several independent sub-tasks in parallel ("many bodies").
- **Autonomous monitors** — NEXUS watches a folder (or a time) and runs an action on its own
  when it triggers, within the limits you set.
- **Self-review** — reads its own logs to surface failing tools/providers, and can draft a
  fix for its own code for you to review (never auto-applied).
- **Click by text** — light computer-use: *"Submit button dabao"* clicks on-screen text via OCR.

### 📣 Proactive engine
- New-email announcements (from + subject, spoken and pushed to Telegram).
- Low-battery warnings at 20% and 10%.
- A **morning briefing** (date, weather, unread mail, today's reminders) — once a day
  automatically, or on demand (*"aaj ki briefing sunao"*), spoken in Hindi when you prefer.
- Optional take-a-break nudge after long continuous PC use.

### 📔 Layered persistent memory
- **Facts** (durable preferences), **Entities** (people/places/projects), **Episodes**
  (dated session summaries) and a **daily journal** — all plain Markdown in a local vault you
  can open in [Obsidian](https://obsidian.md/).
- A background **self-learning loop** distils conversations into all three layers
  automatically. Recall is **ranked by relevance** to your query, not blind truncation.
- **Transparent** — ask *"mere baare mein kya yaad hai"* to see everything stored, and
  *"bhool jao …"* to delete any fact.

### 🌐 Everywhere you are
- **Web HUD** for live status, **Telegram bot** for remote control and notifications, a
  **mobile server** so your phone can talk to NEXUS too, and an optional **Discord bridge**
  (`DISCORD_BOT_TOKEN` + `discord.py`). All optional, all toggleable.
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
          "Nexus"                        ┌────────────────────────────┐
mic ──▶ wake model ──▶ faster-whisper ──▶  Brain (fast-path OR        │
        (neural/STT)      (local STT)    │  agentic loop) ⇄ 190+ tools │
                                         │  + MCP servers + gateways   │
                                         └──────────────┬─────────────┘
        barge-in ◀── you talk over it                   │ reply
                                                        ▼
speakers ◀── sentence-pipelined TTS (Edge neural voices) ◀─┘

background: proactive watchers (mail/battery/briefing) • autonomous monitors • self-learning memory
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
├── tools/                  42 plug-in tool modules (@tool decorator)
│   ├── mcp_client.py       connect MCP servers, expose their tools
│   ├── aerolink_coder.py   clone a repo, code via a gateway, verify + self-fix
│   ├── routines.py         teachable multi-step voice routines
│   ├── swarm.py            run sub-tasks in parallel ("many bodies")
│   ├── self_improve.py     read own logs, propose fixes (human-reviewed)
│   └── monitors.py         autonomous folder/time watchers
├── wakeword/               train the custom neural "nexus" model (datagen/train/eval)
├── integrations/           telegram bot, mobile server, discord bridge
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
| `WAKEWORD_ENGINE` | `auto` | `custom` (neural "nexus") / `transcribe` / `openwakeword` |
| `WAKE_WORD` | `nexus` | Word the transcribe engine listens for |
| `REPLY_LANG` | `auto` | `hi` = always reply in Hindi, `en`, or match the user |
| `FAST_AGENT` | `true` | Instant no-tool replies for chit-chat |
| `MCP_ENABLED` | `true` | Load MCP servers from `mcp_servers.json` |
| `BARGE_IN` | `true` | Talk over NEXUS to interrupt it |
| `CONVERSE_WINDOW` | `8` | Seconds of wake-word-free follow-up listening |
| `WHISPER_MODEL` | `small` | Try `large-v3-turbo` for accuracy (set `WHISPER_ALLOW_DOWNLOAD=true` once) |
| `PROACTIVE` | `true` | Master switch for the watchers |
| `MORNING_BRIEFING_HOUR` | `8` | When the daily briefing may fire |
| `HOME_CITY` | – | City for the briefing's weather line |

The web HUD is opt-in (`--hud`); Telegram/mobile/discord/proactive can be disabled per-run:
`--no-telegram --no-mobile --no-discord --no-proactive`.

## Voice command examples

**English**
- "Nexus, what's the weather in Mumbai?"
- "Nexus, open Chrome and search for the latest cricket score." *(one breath)*
- "Take a screenshot and send it to Mom on WhatsApp."
- "Fix the bug in https://github.com/me/myrepo and check it works." *(clone → code → verify → self-fix)*
- "Watch my Downloads folder and organize new files automatically." *(autonomous monitor)*
- "What do you remember about me?" · "Forget my car detail." *(transparent memory)*

**Hindi / Hinglish**
- "मुंबई का मौसम बताओ।"
- "Nexus, Chrome kholo aur cricket score search karo."
- "Jab main bolun 'padhai mode' to Chrome band karo aur 50 minute ka timer lagao." *(teachable routine)*
- "Aaj ki briefing sunao." · "Ye teen kaam ek saath karo …" *(swarm)*
- "Mummy ko WhatsApp bhejo ki main late ho jaunga."

## Running the tests

The core is covered by a 157-test pytest suite (language detection, wake-word
matching, the fast-agent gate, the MCP client, teachable routines, monitors,
swarm, self-review, settings, the TTS pipeline, layered memory, the brain's
tool loop, proactive watchers, and the HUD's API including its CSRF gate):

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
