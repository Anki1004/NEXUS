"""Logging for NEXUS v5.

Provides ``get_logger(name)`` which returns a logger writing to a rotating file
(``logs/nexus.log``) and a colored console handler. A module-level HUD sink can
be registered via ``set_hud_sink(fn)`` so log records are mirrored to the web HUD;
the sink is always called defensively so the HUD can never break logging.
"""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    from config.settings import settings
    _LOG_DIR = settings.LOG_DIR
except Exception:
    _LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

try:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

_LOG_FILE = _LOG_DIR / "nexus.log"

# ---------------------------------------------------------------------------
# HUD sink
# ---------------------------------------------------------------------------
_hud_sink = None  # type: ignore


def set_hud_sink(fn) -> None:
    """Register a callback ``fn(level:str, msg:str)`` that mirrors log records
    to the HUD. Pass ``None`` to disable."""
    global _hud_sink
    _hud_sink = fn


# ---------------------------------------------------------------------------
# Colored console formatter
# ---------------------------------------------------------------------------
_COLORS = {
    "DEBUG": "\033[36m",     # cyan
    "INFO": "\033[32m",      # green
    "WARNING": "\033[33m",   # yellow
    "ERROR": "\033[31m",     # red
    "CRITICAL": "\033[41m",  # red background
}
_RESET = "\033[0m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


class _ColorFormatter(logging.Formatter):
    def __init__(self, fmt: str, use_color: bool):
        super().__init__(fmt, datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        if self.use_color:
            color = _COLORS.get(record.levelname, "")
            if color:
                return f"{color}{msg}{_RESET}"
        return msg


class _HudHandler(logging.Handler):
    """Forwards records to the registered HUD sink, never raising."""

    def emit(self, record: logging.LogRecord) -> None:
        sink = _hud_sink
        if sink is None:
            return
        try:
            sink(record.levelname, self.format(record))
        except Exception:
            pass


_CONSOLE_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_FILE_FMT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"

_configured: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger. Idempotent per logger name."""
    logger = logging.getLogger(name)
    if name in _configured:
        return logger

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Rotating file handler (DEBUG and up).
    try:
        fh = RotatingFileHandler(
            _LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(_FILE_FMT, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(fh)
    except Exception:
        pass

    # Console handler (INFO and up, colored).
    ch = logging.StreamHandler(stream=sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(_ColorFormatter(_CONSOLE_FMT, _supports_color()))
    logger.addHandler(ch)

    # HUD handler (INFO and up).
    hh = _HudHandler()
    hh.setLevel(logging.INFO)
    hh.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger.addHandler(hh)

    _configured.add(name)
    return logger
