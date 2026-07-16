"""NEXUS v5 - main orchestrator.

Wires together settings, logging, memory, the LLM router, speaker, listener and
the agentic brain; populates the shared ``core.context.ctx``; starts optional
subsystems (HUD, Telegram bot, mobile server) each behind its own try/except;
then runs the voice (or text) interaction loop.

Run:
    python main.py                 # full voice assistant (HUD off by default)
    python main.py --hud           # also start the web Mission Control HUD
    python main.py --no-voice      # keyboard text mode (no mic/tts loop)
    python main.py --selftest      # init everything except the mic loop, report, exit
    python main.py --once "hello"  # handle one command and exit
Flags: --hud (opt-in)  --no-telegram --no-mobile --no-proactive  toggle subsystems.
"""
from __future__ import annotations

import argparse
import sys

# Make the Windows console tolerate non-ASCII (Hindi / Devanagari) output so
# printing a bilingual reply never crashes with UnicodeEncodeError.
for _stream in ("stdout", "stderr"):
    try:
        getattr(sys, _stream).reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --- Always-available core (lightweight) imports ---------------------------
from config.settings import settings
from core.logger import get_logger, set_hud_sink
from core.context import ctx
from core.language import detect_language
from utils.helpers import load_contacts, safe_thread

log = get_logger("nexus.main")

GREETING = "NEXUS online. How can I help you, sir?"
THINKING_HINT = "On it."


# ===========================================================================
# Build the core subsystems
# ===========================================================================
def build_core(want_voice: bool = True):
    """Construct and wire all core subsystems into ``ctx``. Returns ctx."""
    from core.memory import Memory
    from core.llm import LLMRouter
    from core.brain import Brain

    ctx.settings = settings
    ctx.memory = Memory(settings.DATA_DIR)
    ctx.router = LLMRouter(settings)
    ctx.contacts = load_contacts(settings.DATA_DIR)

    # Speaker (TTS) - optional; needed only for spoken output.
    ctx.speaker = None
    try:
        from core.speaker import Speaker

        ctx.speaker = Speaker(settings, get_logger("nexus.speaker"))
    except Exception as e:  # noqa: BLE001
        log.warning("Speaker unavailable: %s", e)

    # Listener (STT) - only build when we actually need the mic.
    ctx.listener = None
    if want_voice:
        try:
            from core.listener import Listener

            ctx.listener = Listener(settings, get_logger("nexus.listener"))
        except Exception as e:  # noqa: BLE001
            log.warning("Listener unavailable: %s", e)

    ctx.brain = Brain(
        ctx.router, _get_registry(), ctx.memory,
        speaker=ctx.speaker, logger=get_logger("nexus.brain"),
    )
    return ctx


def _get_registry():
    """Import the tool layer (registers all tools) and return the registry."""
    try:
        import tools  # noqa: F401 - triggers @tool registrations
    except Exception as e:  # noqa: BLE001
        log.warning("Tool layer failed to import: %s", e)
    from core.registry import registry

    return registry


# ===========================================================================
# Optional subsystems
# ===========================================================================
def start_subsystems(args) -> None:
    """Start HUD / Telegram / mobile, each behind its own guard."""
    # --- HUD -----------------------------------------------------------
    # Off by default: the full voice assistant should not pop a browser tab.
    # Pass --hud to opt in (e.g. when running headless/desktop mode for the
    # web dashboard instead of the mic loop).
    if args.hud:
        try:
            from ui import hud_server  # type: ignore

            safe_thread(hud_server.start, settings.HUD_PORT)
            if hasattr(hud_server, "push_log"):
                set_hud_sink(hud_server.push_log)
            log.info("HUD started on port %s", settings.HUD_PORT)
        except Exception as e:  # noqa: BLE001
            log.warning("HUD not started: %s", e)

    # --- Telegram bot ------------------------------------------------------
    if not args.no_telegram and settings.TELEGRAM_BOT_TOKEN:
        try:
            from integrations import telegram_bot  # type: ignore

            safe_thread(telegram_bot.start)
            if hasattr(telegram_bot, "send"):
                ctx.notify = telegram_bot.send
            log.info("Telegram bot started.")
        except Exception as e:  # noqa: BLE001
            log.warning("Telegram bot not started: %s", e)

    # --- Mobile server -----------------------------------------------------
    if not args.no_mobile:
        try:
            from integrations import mobile_server  # type: ignore

            safe_thread(mobile_server.start, settings.MOBILE_PORT)
            log.info("Mobile server started on port %s", settings.MOBILE_PORT)
        except Exception as e:  # noqa: BLE001
            log.warning("Mobile server not started: %s", e)

    # --- Discord bridge (another 'body' — dormant unless a token is set) -----
    if not getattr(args, "no_discord", False):
        try:
            from integrations.discord_bot import start_discord

            log.info(start_discord())
        except Exception as e:  # noqa: BLE001
            log.warning("Discord bridge not started: %s", e)

    # --- Proactive engine (battery / gmail / briefing / idle watchers) ------
    if not args.no_proactive and getattr(settings, "PROACTIVE", True):
        try:
            from core.proactive import start_proactive

            start_proactive(settings)
        except Exception as e:  # noqa: BLE001
            log.warning("Proactive engine not started: %s", e)


# ===========================================================================
# Modes
# ===========================================================================
def run_selftest() -> int:
    """Initialize everything except the mic loop and print a status report."""
    print("=" * 60)
    print(" NEXUS v5 - SELF TEST")
    print("=" * 60)

    build_core(want_voice=False)
    registry = _get_registry()

    # Registered tools.
    names = sorted(registry.all().keys())
    print(f"\nRegistered tools ({len(names)}):")
    if names:
        for n in names:
            print(f"  - {n}")
    else:
        print("  (none - tool modules not yet implemented)")

    # Tool module load report.
    try:
        import tools

        print(f"\nTool modules: {len(tools.loaded)} loaded, {len(tools.failed)} failed")
        if tools.failed:
            print(f"  failed: {', '.join(tools.failed)}")
    except Exception:
        pass

    # Providers with keys (presence only - never print values).
    print("\nAI providers configured:")
    provider_checks = [
        ("Groq", bool(settings.GROQ_API_KEYS)),
        ("Gemini", bool(settings.GEMINI_API_KEYS)),
        ("Cerebras", bool(settings.CEREBRAS_API_KEY)),
        ("OpenRouter", bool(settings.OPENROUTER_API_KEY)),
        ("GitHub Models", bool(settings.GITHUB_TOKEN)),
        ("NVIDIA (normal)", bool(settings.NVIDIA_KEYS_NORMAL)),
        ("NVIDIA (complex)", bool(settings.NVIDIA_KEYS_COMPLEX)),
        ("NVIDIA (vision)", bool(settings.NVIDIA_KEYS_VISION)),
        ("Ollama", True),
    ]
    for label, ok in provider_checks:
        print(f"  [{'x' if ok else ' '}] {label}")

    print("\nOther integrations:")
    for label, ok in [
        ("ElevenLabs TTS", bool(settings.ELEVENLABS_API_KEY)),
        ("OpenWeather", bool(settings.OPENWEATHER_API_KEY)),
        ("Telegram", bool(settings.TELEGRAM_BOT_TOKEN)),
        ("ngrok", bool(settings.NGROK_AUTHTOKEN)),
    ]:
        print(f"  [{'x' if ok else ' '}] {label}")

    print(f"\nSpeaker ready: {ctx.speaker is not None}")
    print("Self test complete.")
    return 0


def run_once(text: str) -> int:
    """Handle a single text command and exit."""
    build_core(want_voice=False)
    lang = detect_language(text)
    reply = ctx.brain.handle(text, lang)
    print(reply)
    if ctx.speaker is not None:
        try:
            ctx.speaker.say(reply, language=lang, blocking=True)
        except Exception:
            pass
    return 0


def _start_learning(enabled: bool = True) -> None:
    """Start the background self-learning loop (uses ctx.router + ctx.memory)."""
    if not enabled:
        return
    try:
        from core.self_learning import start_self_learning

        start_self_learning(ctx.router, ctx.memory, interval_minutes=30)
    except Exception as e:  # noqa: BLE001
        log.warning("Self-learning loop not started: %s", e)


def run_text_loop(learn: bool = True) -> int:
    """Keyboard text mode: read lines, answer, no mic/tts loop required."""
    build_core(want_voice=False)
    _start_learning(learn)
    print(GREETING)
    print("(text mode - type your command, or 'exit' to quit)")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "bye"):
            break
        lang = detect_language(text)
        reply = ctx.brain.handle(text, lang)
        print(f"nexus> {reply}")
    return 0


# Phrases that end a conversation window and send NEXUS back to the wake word.
_DISMISSALS = {
    "stop", "bye", "goodbye", "thanks", "thank you", "nothing", "no", "cancel",
    "bas", "kuch nahi", "rehne do", "nahi", "बस", "कुछ नहीं", "रहने दो", "नहीं",
}


def run_voice_loop(learn: bool = True) -> int:
    """Full voice mode: wake word -> conversation window -> think -> speak.

    Real-time behaviours:
    * The reply is spoken through the pipelined Speaker (first sentence starts
      while the rest is still synthesizing).
    * Barge-in: talking over NEXUS cuts the speech and is treated as the next
      command immediately (toggle with BARGE_IN).
    * Conversation window: after each reply NEXUS keeps listening for
      CONVERSE_WINDOW seconds so follow-ups don't need the wake word again.
    """
    import time as _time

    from core.hud_link import hud_state

    build_core(want_voice=True)
    _start_learning(learn)

    if ctx.listener is None:
        log.error("No microphone/STT available; falling back to text mode.")
        return run_text_loop(learn=False)  # learning already started above

    speaker = ctx.speaker
    listener = ctx.listener
    barge_in = bool(getattr(settings, "BARGE_IN", True))
    window = float(getattr(settings, "CONVERSE_WINDOW", 8.0) or 0.0)

    def speak_and_watch(text, lang="en") -> bool:
        """Speak ``text``; block until finished. True if the user barged in."""
        if speaker is None:
            print(f"nexus> {text}")
            return False
        try:
            speaker.say(text, language=lang)
        except Exception:  # noqa: BLE001
            print(f"nexus> {text}")
            return False
        hud_state("speaking")
        try:
            if barge_in:
                # Give the pipeline a beat to start producing sound, then watch
                # the mic for the user talking over NEXUS.
                deadline = _time.time() + 3.0
                while not speaker.is_busy() and _time.time() < deadline:
                    _time.sleep(0.05)
                if listener.wait_for_interrupt(speaker.is_busy, max_wait=180):
                    speaker.stop()
                    return True
            else:
                speaker.wait_done()
            return False
        finally:
            hud_state("idle")

    speak_and_watch(GREETING)
    log.info("Listening for wake word '%s'...", settings.WAKE_WORD)

    while True:
        try:
            hud_state("idle")
            if not listener.wait_for_wake():
                continue

            # --- conversation session: stay engaged until the window ends ---
            timeout = 8.0
            # "nexus open chrome" in one breath: the listener may have already
            # captured the command together with the wake word.
            pending = listener.take_pending_utterance()
            while True:
                hud_state("listening")
                if pending:
                    text, lang = pending
                    pending = None
                else:
                    text, lang = listener.listen_once(timeout=timeout)
                if not text:
                    hud_state("idle")
                    break  # window expired -> back to the wake word
                if text.lower().strip(" .!?") in _DISMISSALS:
                    speak_and_watch("Okay.", lang)
                    break

                # The hint plays while the brain is already working.
                if speaker is not None:
                    try:
                        speaker.say(THINKING_HINT, language=lang)
                    except Exception:  # noqa: BLE001
                        pass
                reply = ctx.brain.handle(text, lang)
                # Voice must follow the language the reply is actually IN
                # (REPLY_LANG may force Hindi even for English questions, and
                # the model can legitimately answer in the other language).
                reply_lang = detect_language(reply) if reply else lang
                interrupted = speak_and_watch(reply, reply_lang)

                if interrupted:
                    # User is already talking - capture it right away.
                    timeout = 8.0
                    continue
                if window <= 0:
                    break
                timeout = window
        except KeyboardInterrupt:
            print()
            break
        except Exception as e:  # noqa: BLE001
            log.error("Voice loop error: %s", e)
    return 0


# ===========================================================================
# Entry point
# ===========================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="NEXUS v5 voice assistant")
    p.add_argument("--hud", action="store_true",
                   help="also start the web Mission Control HUD (off by default)")
    p.add_argument("--no-voice", action="store_true",
                   help="keyboard text mode (no mic/tts loop)")
    p.add_argument("--no-telegram", action="store_true", help="don't start Telegram bot")
    p.add_argument("--no-mobile", action="store_true", help="don't start mobile server")
    p.add_argument("--no-discord", action="store_true", help="don't start the Discord bridge")
    p.add_argument("--no-proactive", action="store_true",
                   help="don't start the proactive watchers (battery/gmail/briefing)")
    p.add_argument("--selftest", action="store_true",
                   help="initialize everything except the mic loop, report, and exit")
    p.add_argument("--once", metavar="TEXT", default=None,
                   help="handle one text command and exit")
    p.add_argument("--no-learn", action="store_true",
                   help="don't start the background self-learning loop")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # Modes that never touch the mic loop or subsystems.
    if args.selftest:
        return run_selftest()
    if args.once is not None:
        return run_once(args.once)

    # Start optional background subsystems (each guarded).
    try:
        start_subsystems(args)
    except Exception as e:  # noqa: BLE001
        log.warning("Subsystem startup issue: %s", e)

    learn = not args.no_learn
    if args.no_voice:
        return run_text_loop(learn=learn)
    return run_voice_loop(learn=learn)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
