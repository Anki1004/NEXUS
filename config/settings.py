"""Central configuration for NEXUS v5.

Loads secrets and tunables from the project-root ``.env`` file and exposes a
single module-level ``settings`` singleton used everywhere in the codebase.

Secret values are NEVER printed by this module. Use ``settings.has(name)`` to
check presence without revealing the value.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv is a hard dep but degrade anyway
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False


# Project root = parent of the "config" directory.
_BASE_DIR = Path(__file__).resolve().parent.parent


def _split_csv(raw: str) -> list[str]:
    """Comma-split a string into a clean list of non-empty stripped tokens."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


class Settings:
    """Typed, validated view over environment configuration."""

    def __init__(self) -> None:
        # Load .env from the project root (does not override real OS env vars).
        env_path = _BASE_DIR / ".env"
        load_dotenv(dotenv_path=env_path, override=False)

        # ---- Paths -------------------------------------------------------
        self.BASE_DIR: Path = _BASE_DIR
        self.DATA_DIR: Path = _BASE_DIR / "data"
        self.LOG_DIR: Path = _BASE_DIR / "logs"
        self.KNOWN_FACES_DIR: Path = _BASE_DIR / "known_faces"
        for d in (self.DATA_DIR, self.LOG_DIR):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

        # ---- Single-value secrets / config (str, '' if absent) ----------
        self.ANTHROPIC_API_KEY = self._s("ANTHROPIC_API_KEY")
        self.OPENROUTER_API_KEY = self._s("OPENROUTER_API_KEY")
        self.OPENROUTER_MODEL = self._s("OPENROUTER_MODEL")
        self.CEREBRAS_API_KEY = self._s("CEREBRAS_API_KEY")
        self.GLM_MODEL = self._s("GLM_MODEL")
        # Global (z.ai) endpoint by default; set to https://open.bigmodel.cn/api/paas/v4
        # for the China endpoint instead.
        self.GLM_BASE_URL = self._s("GLM_BASE_URL", "https://api.z.ai/api/paas/v4") or (
            "https://api.z.ai/api/paas/v4"
        )
        self.NVIDIA_MODEL_COMPLEX = self._s("NVIDIA_MODEL_COMPLEX")
        self.NVIDIA_MODEL_NORMAL = self._s("NVIDIA_MODEL_NORMAL")
        self.NVIDIA_MODEL_VISION = self._s("NVIDIA_MODEL_VISION")
        self.SERPER_API_KEY = self._s("SERPER_API_KEY")
        self.EXA_API_KEY = self._s("EXA_API_KEY")
        self.ELEVENLABS_API_KEY = self._s("ELEVENLABS_API_KEY")
        self.ELEVENLABS_VOICE_ID = self._s("ELEVENLABS_VOICE_ID")
        self.NGROK_AUTHTOKEN = self._s("NGROK_AUTHTOKEN")
        self.TELEGRAM_BOT_TOKEN = self._s("TELEGRAM_BOT_TOKEN")
        self.TELEGRAM_CHAT_ID = self._s("TELEGRAM_CHAT_ID")
        self.OPENWEATHER_API_KEY = self._s("OPENWEATHER_API_KEY")
        self.GITHUB_TOKEN = self._s("GITHUB_TOKEN")
        self.OLLAMA_CODE_MODEL = self._s("OLLAMA_CODE_MODEL")
        self.OLLAMA_VISION_MODEL = self._s("OLLAMA_VISION_MODEL", "llava:7b")
        self.WINDOWS_UNLOCK_PASSWORD = self._s("WINDOWS_UNLOCK_PASSWORD")
        self.NEXUS_MOBILE_TOKEN = self._s("NEXUS_MOBILE_TOKEN")

        # ---- Multi-value secrets (list[str], [] if absent) --------------
        # The contract names sometimes differ from the .env names; accept both
        # the plural contract name and the singular legacy name.
        self.GROQ_API_KEYS = self._csv("GROQ_API_KEYS", "GROQ_API_KEY")
        self.GEMINI_API_KEYS = self._csv("GEMINI_API_KEYS", "GEMINI_API_KEY")
        self.GLM_API_KEYS = self._csv("GLM_API_KEYS", "GLM_API_KEY")
        self.NVIDIA_KEYS_COMPLEX = self._csv("NVIDIA_API_KEYS_COMPLEX")
        self.NVIDIA_KEYS_NORMAL = self._csv("NVIDIA_API_KEYS_NORMAL")
        self.NVIDIA_KEYS_VISION = self._csv("NVIDIA_API_KEYS_VISION")
        self.TAVILY_API_KEYS = self._csv("TAVILY_API_KEYS", "TAVILY_API_KEY")
        self.HUGGINGFACE_API_KEYS = self._csv(
            "HUGGINGFACE_API_KEYS", "HUGGINGFACE_API_KEY"
        )

        # ---- Non-secret tunables ----------------------------------------
        # How NEXUS addresses you in its system prompt (kept out of the code
        # so the repo stays personal-data-free).
        self.NEXUS_USER_NAME = self._s("NEXUS_USER_NAME", "")
        self.WAKE_WORD = self._s("WAKE_WORD", "nexus").lower() or "nexus"
        # 'small' is already cached locally; 'base' wasn't and its download hit a
        # Windows "access denied" on the HF cache, breaking STT.
        self.WHISPER_MODEL = self._s("WHISPER_MODEL", "small") or "small"
        # Allow faster-whisper to download a model not yet in the HF cache
        # (needed once when switching to e.g. 'large-v3-turbo' / 'distil-large-v3').
        self.WHISPER_ALLOW_DOWNLOAD = self._b("WHISPER_ALLOW_DOWNLOAD", False)
        # 'edge' (natural, free, needs internet) -> falls back to pyttsx3 offline.
        self.TTS_ENGINE = self._s("TTS_ENGINE", "edge") or "edge"
        self.EDGE_TTS_VOICE_EN = self._s("EDGE_TTS_VOICE_EN", "en-GB-RyanNeural")
        self.EDGE_TTS_VOICE_HI = self._s("EDGE_TTS_VOICE_HI", "hi-IN-MadhurNeural")
        self.EDGE_TTS_RATE = self._s("EDGE_TTS_RATE", "+8%")
        self.LANG_DEFAULT = self._s("LANG_DEFAULT", "en") or "en"
        self.HUD_PORT = self._i("HUD_PORT", 5000)
        self.MOBILE_PORT = self._i("MOBILE_PORT", 8000)
        self.OLLAMA_HOST = (
            self._s("OLLAMA_HOST", "http://localhost:11434")
            or "http://localhost:11434"
        )

        # ---- Voice pipeline (wake word / barge-in / conversation) --------
        # 'auto': custom "nexus" model if trained -> openWakeWord -> transcribe.
        # 'custom' | 'openwakeword' | 'transcribe' force a specific engine.
        self.WAKEWORD_ENGINE = self._s("WAKEWORD_ENGINE", "auto") or "auto"
        # Locally trained neural "nexus" detector (wakeword/train.py output).
        self.CUSTOM_WAKE_MODEL = self._s("CUSTOM_WAKE_MODEL", "")
        # 0 = use the threshold calibrated at training time.
        self.CUSTOM_WAKE_THRESHOLD = self._f("CUSTOM_WAKE_THRESHOLD", 0.0)
        # Pretrained openWakeWord model: hey_jarvis / alexa / hey_mycroft ...
        self.OPENWAKEWORD_MODEL = self._s("OPENWAKEWORD_MODEL", "hey_jarvis")
        self.WAKEWORD_THRESHOLD = self._f("WAKEWORD_THRESHOLD", 0.5)
        # Discord bridge (optional; needs discord.py + this token).
        self.DISCORD_BOT_TOKEN = self._s("DISCORD_BOT_TOKEN")
        # Autonomous monitors (folder/time watchers that run actions).
        self.MONITORS_ENABLED = self._b("MONITORS_ENABLED", True)
        # MCP (Model Context Protocol): connect external tool servers declared
        # in mcp_servers.json and expose their tools to the LLM.
        self.MCP_ENABLED = self._b("MCP_ENABLED", True)
        self.MCP_CONFIG = self._s("MCP_CONFIG", "")
        # Fast agent: answer purely-conversational, no-tool queries with one
        # quick call (no tool specs, no agentic loop). Set false to always use
        # the full agent.
        self.FAST_AGENT = self._b("FAST_AGENT", True)
        # AeroLink gateway (Anthropic-compatible proxy) for repo coding tasks.
        self.AEROLINK_API_KEY = self._s("AEROLINK_API_KEY", "")
        self.AEROLINK_BASE_URL = self._s("AEROLINK_BASE_URL", "https://capi.aerolink.lat")
        self.AEROLINK_MODEL = self._s("AEROLINK_MODEL", "claude-sonnet-5")
        # Reply language policy: auto (match the user), hi (always Hindi),
        # en (always English). Voice follows the reply text's language.
        self.REPLY_LANG = (self._s("REPLY_LANG", "auto") or "auto").lower()
        # Short rising chime right after the wake word is detected, so you
        # know NEXUS is listening before you speak the command.
        self.WAKE_CHIME = self._b("WAKE_CHIME", True)
        # Interrupt NEXUS mid-sentence by speaking over it.
        self.BARGE_IN = self._b("BARGE_IN", True)
        # After a reply, keep listening this many seconds for a follow-up
        # WITHOUT requiring the wake word again. 0 disables.
        self.CONVERSE_WINDOW = self._f("CONVERSE_WINDOW", 8.0)

        # ---- Proactive engine ---------------------------------------------
        self.PROACTIVE = self._b("PROACTIVE", True)
        self.PROACTIVE_GMAIL = self._b("PROACTIVE_GMAIL", True)
        self.PROACTIVE_BATTERY = self._b("PROACTIVE_BATTERY", True)
        self.PROACTIVE_BRIEFING = self._b("PROACTIVE_BRIEFING", True)
        self.PROACTIVE_IDLE = self._b("PROACTIVE_IDLE", False)
        self.GMAIL_CHECK_MIN = self._f("GMAIL_CHECK_MIN", 5.0)
        self.MORNING_BRIEFING_HOUR = self._i("MORNING_BRIEFING_HOUR", 8)
        self.BREAK_AFTER_MIN = self._f("BREAK_AFTER_MIN", 120.0)
        self.HOME_CITY = self._s("HOME_CITY", "")

    # ------------------------------------------------------------------ #
    # Internal readers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _s(name: str, default: str = "") -> str:
        val = os.getenv(name)
        return val.strip() if isinstance(val, str) else default

    @classmethod
    def _csv(cls, *names: str) -> list[str]:
        """Return CSV list from the first env name that has a value."""
        for name in names:
            raw = os.getenv(name)
            if raw and raw.strip():
                return _split_csv(raw)
        return []

    @staticmethod
    def _i(name: str, default: int) -> int:
        raw = os.getenv(name)
        try:
            return int(str(raw).strip())
        except Exception:
            return default

    @staticmethod
    def _f(name: str, default: float) -> float:
        raw = os.getenv(name)
        try:
            return float(str(raw).strip())
        except Exception:
            return default

    @staticmethod
    def _b(name: str, default: bool) -> bool:
        raw = os.getenv(name)
        if raw is None or not str(raw).strip():
            return default
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    # ------------------------------------------------------------------ #
    # Public helpers
    # ------------------------------------------------------------------ #
    def get(self, name: str, default=None):
        """Return the attribute ``name`` if present, else env var, else default."""
        if hasattr(self, name):
            return getattr(self, name)
        val = os.getenv(name)
        return val if val is not None else default

    def has(self, name: str) -> bool:
        """True if the named secret/config is present and non-empty.

        Works for both single-value (str) and multi-value (list) attributes.
        """
        val = self.get(name, None)
        if val is None:
            return False
        if isinstance(val, (list, tuple, dict, set)):
            return len(val) > 0
        if isinstance(val, str):
            return bool(val.strip())
        return True


# Module-level singleton.
settings = Settings()
