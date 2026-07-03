"""Spotify playback control tools for NEXUS v5.

Drives an active Spotify session (Spotify Connect) via the Web API using the
``spotipy`` library. Exposes voice-friendly tools to play / search, pause,
skip, go back, and report what's currently playing.

Tools
-----
* ``spotify_play``     - search for a track and play it, or just resume.
* ``spotify_pause``    - pause the current playback.
* ``spotify_next``     - skip to the next track.
* ``spotify_previous`` - go back to the previous track.
* ``spotify_current``  - say what's currently playing.
* ``spotify_search``   - search the catalog and list a few matches.

Setup
-----
Requires a Spotify developer app (free) and these settings/env keys:
    SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET
and optionally:
    SPOTIFY_REDIRECT_URI  (default http://localhost:8888/callback)

The OAuth token is cached at ``data/spotify_token.json`` so the browser
authorisation flow only happens once. Controlling playback requires an active
Spotify device (the desktop/mobile app open and recently used).

Every tool follows the NEXUS contract: it catches its own exceptions and
returns a short spoken-friendly string, and never raises. The heavy
``spotipy`` import is done lazily inside the helpers so a missing dependency
only disables these tools rather than breaking startup.
"""
from __future__ import annotations

import os
from pathlib import Path

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# OAuth scope needed to read and control playback.
_SCOPE = "user-modify-playback-state user-read-playback-state"

# Default OAuth redirect URI (must also be whitelisted in the Spotify app).
_DEFAULT_REDIRECT = "http://localhost:8888/callback"


# --------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------- #
def _setting(name: str, default: str = "") -> str:
    """Read an optional config/env value via ctx.settings, then the singleton.

    Returns a stripped string, or ``default`` if unset. Never raises.
    """
    # Preferred path: the live context settings populated by main.py.
    try:
        val = ctx.settings.get(name, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    # Fallback: the settings singleton (import-safe at call time).
    try:
        from config.settings import settings as _s
        val = _s.get(name, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    # Last resort: raw environment.
    raw = os.getenv(name)
    if raw and raw.strip():
        return raw.strip()
    return default


def _data_dir() -> Path:
    """Return the project data directory, falling back sensibly."""
    # Prefer the configured DATA_DIR.
    try:
        d = ctx.settings.get("DATA_DIR", None)
        if d:
            p = Path(d)
            p.mkdir(parents=True, exist_ok=True)
            return p
    except Exception:
        pass
    try:
        from config.settings import settings as _s
        p = Path(_s.DATA_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        pass
    # Final fallback: <project_root>/data relative to this file.
    p = Path(__file__).resolve().parent.parent / "data"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return p


def _token_cache_path() -> str:
    """Absolute path to the cached OAuth token file."""
    return str(_data_dir() / "spotify_token.json")


def _credentials():
    """Return (client_id, client_secret, redirect_uri) or None if incomplete."""
    client_id = _setting("SPOTIFY_CLIENT_ID")
    client_secret = _setting("SPOTIFY_CLIENT_SECRET")
    redirect = _setting("SPOTIFY_REDIRECT_URI", _DEFAULT_REDIRECT)
    if not client_id or not client_secret:
        return None
    return client_id, client_secret, redirect


_SETUP_MSG = (
    "Spotify isn't set up yet. Add SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET "
    "from a Spotify developer app to your settings, and install spotipy."
)


# --------------------------------------------------------------------------- #
# Client factory
# --------------------------------------------------------------------------- #
def _get_client():
    """Build an authenticated spotipy client.

    Returns a tuple ``(client, error_message)``. On success ``client`` is the
    spotipy.Spotify instance and ``error_message`` is None. On failure
    ``client`` is None and ``error_message`` is a friendly string to speak.
    """
    creds = _credentials()
    if creds is None:
        return None, _SETUP_MSG
    client_id, client_secret, redirect = creds

    # Lazy import: missing dependency disables only this tool group.
    try:
        import spotipy  # type: ignore
        from spotipy.oauth2 import SpotifyOAuth  # type: ignore
    except Exception:
        log.error("spotipy is not installed")
        return None, (
            "Spotify support isn't installed. Please install the spotipy package."
        )

    try:
        from spotipy.cache_handler import CacheFileHandler  # type: ignore
        cache_handler = CacheFileHandler(cache_path=_token_cache_path())
        auth = SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect,
            scope=_SCOPE,
            cache_handler=cache_handler,
            open_browser=True,
        )
    except Exception:
        # Older spotipy without CacheFileHandler: fall back to cache_path kwarg.
        try:
            auth = SpotifyOAuth(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri=redirect,
                scope=_SCOPE,
                cache_path=_token_cache_path(),
                open_browser=True,
            )
        except Exception as e:  # noqa: BLE001
            log.error("Failed to build SpotifyOAuth: %s", e)
            return None, "Sorry, I couldn't set up Spotify authentication."

    try:
        client = spotipy.Spotify(auth_manager=auth, requests_timeout=12)
        return client, None
    except Exception as e:  # noqa: BLE001
        log.error("Failed to build Spotify client: %s", e)
        return None, "Sorry, I couldn't connect to Spotify."


def _active_device_id(client):
    """Return the id of an active/usable Spotify device, or None.

    Prefers the currently active device; otherwise falls back to the first
    available device so playback commands have somewhere to go.
    """
    try:
        info = client.devices() or {}
        devices = info.get("devices") or []
    except Exception as e:  # noqa: BLE001
        log.error("Failed to list Spotify devices: %s", e)
        return None
    if not devices:
        return None
    for dev in devices:
        if dev.get("is_active"):
            return dev.get("id")
    return devices[0].get("id")


def _no_device_msg() -> str:
    return (
        "I couldn't find an active Spotify device. Open Spotify on your phone "
        "or computer and start playing something first."
    )


def _track_label(item) -> str:
    """Build a 'Track by Artist' label from a Spotify track object."""
    if not item:
        return "the current track"
    name = item.get("name") or "Unknown track"
    artists = item.get("artists") or []
    artist_names = ", ".join(a.get("name", "") for a in artists if a.get("name"))
    if artist_names:
        return f"{name} by {artist_names}"
    return name


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="spotify_play",
    description=(
        "Play music on Spotify. If a search query (song, artist, or album) is "
        "given, search for it and play the top result. With no query, resume "
        "the currently paused playback. Requires Spotify open on a device."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "What to play, e.g. 'Bohemian Rhapsody' or 'lofi beats'. "
                    "Optional; omit to simply resume."
                ),
            }
        },
        "required": [],
    },
)
def spotify_play(query=None):
    try:
        client, err = _get_client()
        if client is None:
            return err

        device_id = _active_device_id(client)
        if device_id is None:
            return _no_device_msg()

        q = (str(query).strip() if query is not None else "")
        if not q:
            # No query: resume playback.
            try:
                client.start_playback(device_id=device_id)
            except Exception as e:  # noqa: BLE001
                log.error("spotify resume failed: %s", e)
                return "I couldn't resume playback. Try playing something first."
            return "Resuming playback."

        # Search for a track and play it.
        try:
            results = client.search(q=q, type="track", limit=1)
        except Exception as e:  # noqa: BLE001
            log.error("spotify search failed: %s", e)
            return "Sorry, I couldn't search Spotify right now."

        items = (((results or {}).get("tracks") or {}).get("items")) or []
        if not items:
            return f"I couldn't find anything on Spotify for {q}."

        track = items[0]
        uri = track.get("uri")
        if not uri:
            return f"I couldn't play {q} right now."
        try:
            client.start_playback(device_id=device_id, uris=[uri])
        except Exception as e:  # noqa: BLE001
            log.error("spotify start_playback failed: %s", e)
            return "I found the track but couldn't start playback on your device."
        return f"Now playing {_track_label(track)}."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_play failed: %s", e)
        return "Sorry, I couldn't play that on Spotify."


@tool(
    name="spotify_pause",
    description="Pause the current Spotify playback.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def spotify_pause():
    try:
        client, err = _get_client()
        if client is None:
            return err
        device_id = _active_device_id(client)
        if device_id is None:
            return _no_device_msg()
        try:
            client.pause_playback(device_id=device_id)
        except Exception as e:  # noqa: BLE001
            log.error("spotify pause failed: %s", e)
            return "Nothing seems to be playing on Spotify right now."
        return "Playback paused."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_pause failed: %s", e)
        return "Sorry, I couldn't pause Spotify."


@tool(
    name="spotify_next",
    description="Skip to the next track on Spotify.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def spotify_next():
    try:
        client, err = _get_client()
        if client is None:
            return err
        device_id = _active_device_id(client)
        if device_id is None:
            return _no_device_msg()
        try:
            client.next_track(device_id=device_id)
        except Exception as e:  # noqa: BLE001
            log.error("spotify next failed: %s", e)
            return "I couldn't skip to the next track."
        return "Skipped to the next track."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_next failed: %s", e)
        return "Sorry, I couldn't skip the track on Spotify."


@tool(
    name="spotify_previous",
    description="Go back to the previous track on Spotify.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def spotify_previous():
    try:
        client, err = _get_client()
        if client is None:
            return err
        device_id = _active_device_id(client)
        if device_id is None:
            return _no_device_msg()
        try:
            client.previous_track(device_id=device_id)
        except Exception as e:  # noqa: BLE001
            log.error("spotify previous failed: %s", e)
            return "I couldn't go to the previous track."
        return "Going back to the previous track."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_previous failed: %s", e)
        return "Sorry, I couldn't go back on Spotify."


@tool(
    name="spotify_current",
    description="Say what's currently playing on Spotify.",
    parameters={"type": "object", "properties": {}, "required": []},
)
def spotify_current():
    try:
        client, err = _get_client()
        if client is None:
            return err
        try:
            playback = client.current_playback()
        except Exception as e:  # noqa: BLE001
            log.error("spotify current_playback failed: %s", e)
            return "Sorry, I couldn't check what's playing on Spotify."

        if not playback or not playback.get("item"):
            return "Nothing is playing on Spotify right now."

        item = playback.get("item") or {}
        label = _track_label(item)
        if playback.get("is_playing"):
            return f"Currently playing {label}."
        return f"Paused on {label}."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_current failed: %s", e)
        return "Sorry, I couldn't check Spotify right now."


@tool(
    name="spotify_search",
    description=(
        "Search the Spotify catalog for tracks matching a query and return a "
        "short list of the top matches. Does not start playback."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Song, artist, or album to search for.",
            }
        },
        "required": ["query"],
    },
)
def spotify_search(query):
    try:
        q = (str(query).strip() if query is not None else "")
        if not q:
            return "What would you like me to search for on Spotify?"

        client, err = _get_client()
        if client is None:
            return err

        try:
            results = client.search(q=q, type="track", limit=5)
        except Exception as e:  # noqa: BLE001
            log.error("spotify_search query failed: %s", e)
            return "Sorry, I couldn't search Spotify right now."

        items = (((results or {}).get("tracks") or {}).get("items")) or []
        if not items:
            return f"I couldn't find anything on Spotify for {q}."

        labels = [_track_label(it) for it in items[:5]]
        if len(labels) == 1:
            return f"I found {labels[0]}."
        listed = "; ".join(f"{i + 1}. {lbl}" for i, lbl in enumerate(labels))
        return f"Top Spotify results for {q}: {listed}."
    except Exception as e:  # noqa: BLE001
        log.error("spotify_search failed: %s", e)
        return "Sorry, I couldn't search Spotify right now."
