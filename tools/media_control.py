"""Media playback / volume control tools for NEXUS v5 (Windows).

Sends Windows multimedia virtual-key events via ``ctypes.windll.user32.keybd_event``
so NEXUS can drive whatever media app currently owns playback (Spotify, browser,
VLC, the Groove/Media Player, etc.) exactly like a keyboard's media keys.

Each function is a registered ``@tool`` returning a short, voice-friendly string.
Exceptions never escape: they are logged and a friendly message is returned.
"""
from __future__ import annotations

import ctypes

from core.registry import tool
from core.context import ctx  # noqa: F401  (kept available per tool contract)
from core.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Windows multimedia virtual-key codes
# ---------------------------------------------------------------------------
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_VOLUME_MUTE = 0xAD

# keybd_event flags
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002


def _tap_key(vk_code: int) -> bool:
    """Send a single key-down + key-up for ``vk_code`` via keybd_event.

    Returns True on success. Raises only if ``user32`` is unavailable, which the
    callers handle. Media keys are extended keys, so we set the extended flag.
    """
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    # Key down
    user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY, 0)
    # Key up
    user32.keybd_event(vk_code, 0, _KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP, 0)
    return True


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool(
    name="media_play_pause",
    description=(
        "Toggle play/pause for the currently active media player (Spotify, "
        "YouTube/browser, VLC, etc.). Use for 'play', 'pause', 'resume', "
        "'stop the music for a sec'."
    ),
    parameters={"type": "object", "properties": {}},
)
def media_play_pause():
    try:
        _tap_key(VK_MEDIA_PLAY_PAUSE)
        return "Toggled play and pause."
    except Exception as e:
        log.error("media_play_pause failed: %s", e)
        return "Sorry, I couldn't toggle playback."


@tool(
    name="media_next",
    description=(
        "Skip to the next track/song in the active media player. Use for "
        "'next', 'skip', 'next song', 'play the next track'."
    ),
    parameters={"type": "object", "properties": {}},
)
def media_next():
    try:
        _tap_key(VK_MEDIA_NEXT_TRACK)
        return "Skipped to the next track."
    except Exception as e:
        log.error("media_next failed: %s", e)
        return "Sorry, I couldn't skip to the next track."


@tool(
    name="media_previous",
    description=(
        "Go back to the previous track/song in the active media player. Use for "
        "'previous', 'go back', 'last song', 'play the previous track'."
    ),
    parameters={"type": "object", "properties": {}},
)
def media_previous():
    try:
        _tap_key(VK_MEDIA_PREV_TRACK)
        return "Went back to the previous track."
    except Exception as e:
        log.error("media_previous failed: %s", e)
        return "Sorry, I couldn't go to the previous track."


@tool(
    name="media_stop",
    description=(
        "Stop media playback in the active media player. Use for 'stop the "
        "music', 'stop playback', 'stop the song'."
    ),
    parameters={"type": "object", "properties": {}},
)
def media_stop():
    try:
        _tap_key(VK_MEDIA_STOP)
        return "Stopped playback."
    except Exception as e:
        log.error("media_stop failed: %s", e)
        return "Sorry, I couldn't stop playback."


@tool(
    name="volume_mute_toggle",
    description=(
        "Toggle the system master volume mute on or off. Use for 'mute', "
        "'unmute', 'silence', 'toggle mute'."
    ),
    parameters={"type": "object", "properties": {}},
)
def volume_mute_toggle():
    try:
        _tap_key(VK_VOLUME_MUTE)
        return "Toggled mute."
    except Exception as e:
        log.error("volume_mute_toggle failed: %s", e)
        return "Sorry, I couldn't toggle mute."
