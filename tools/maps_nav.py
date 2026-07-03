"""Maps and navigation tools for NEXUS v5.

Exposes voice-friendly mapping helpers backed by Google Maps web URLs (opened
in the default browser via the stdlib ``webbrowser`` module) and, when useful,
the OpenWeather geocoding API for turning place names or coordinates into a
human label / coordinates.

Tools provided:

* ``open_map``       - open Google Maps centred on a location (or just return
                       the link if a browser can't be opened).
* ``get_directions`` - open Google Maps directions from an origin to a
                       destination with a chosen travel mode.
* ``find_nearby``    - search Google Maps for a kind of place near a location.
* ``share_location`` - resolve a location to coordinates and produce a
                       shareable Google Maps link.

Every function follows the NEXUS tool contract:
    * decorated with ``@tool(...)`` so it auto-registers at import time,
    * takes keyword args matching its JSON-Schema ``properties``,
    * wraps work in try/except and returns a short, spoken-friendly string,
    * never raises.

All heavy / optional imports (``requests``) are done lazily inside the
functions so a missing dependency only degrades the single tool that needs it
rather than breaking the whole module import. No new pip dependencies are
required: ``webbrowser`` and ``urllib`` are stdlib and ``requests`` already
ships with NEXUS.
"""
from __future__ import annotations

import urllib.parse
import webbrowser

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# OpenWeather geocoding endpoints (used only to enrich results; never required).
_GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
_REVERSE_GEO_URL = "https://api.openweathermap.org/geo/1.0/reverse"

_TIMEOUT = 12  # seconds for any single HTTP request

# Google Maps web endpoints (these work without any API key).
_MAPS_SEARCH = "https://www.google.com/maps/search/?api=1"
_MAPS_DIR = "https://www.google.com/maps/dir/?api=1"

# Accepted Google Maps travel modes mapped from friendly spoken aliases.
_MODES = {
    "driving": "driving",
    "drive": "driving",
    "car": "driving",
    "walking": "walking",
    "walk": "walking",
    "foot": "walking",
    "bicycling": "bicycling",
    "cycling": "bicycling",
    "bike": "bicycling",
    "bicycle": "bicycling",
    "transit": "transit",
    "public": "transit",
    "bus": "transit",
    "train": "transit",
    "metro": "transit",
}


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _api_key() -> str:
    """Return the OpenWeather API key or '' if not configured.

    Geocoding is purely optional enrichment here, so a missing key never
    disables a tool - it just means we skip the coordinate lookup.
    """
    try:
        return (ctx.settings.OPENWEATHER_API_KEY or "").strip()
    except Exception:
        # ctx.settings may be unset very early; fall back to the singleton.
        try:
            from config.settings import settings as _s
            return (_s.OPENWEATHER_API_KEY or "").strip()
        except Exception:
            return ""


def _default_location() -> str:
    """Return a configured home/default location, or a sensible fallback."""
    try:
        for key in ("HOME_LOCATION", "DEFAULT_LOCATION", "DEFAULT_CITY",
                    "WEATHER_CITY"):
            val = ctx.settings.get(key, "")
            if val and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return "my location"


def _clean(value) -> str:
    """Trim a value to a clean string ('' for None/blank)."""
    if value is None:
        return ""
    return str(value).strip()


def _open_url(url: str) -> bool:
    """Open ``url`` in the default browser. Returns True on apparent success."""
    try:
        return bool(webbrowser.open(url, new=2, autoraise=True))
    except Exception as e:  # noqa: BLE001
        log.error("webbrowser.open failed: %s", e)
        return False


def _resolve_mode(mode) -> str:
    """Map a spoken travel mode to a Google Maps mode (default 'driving')."""
    m = _clean(mode).lower()
    return _MODES.get(m, "driving")


def _geocode(place: str):
    """Resolve a place name to (lat, lon, display) via OpenWeather geocoding.

    Returns ``None`` if geocoding is unavailable or the place is not found.
    Never raises.
    """
    key = _api_key()
    if not key or not place:
        return None
    try:
        import requests
        resp = requests.get(
            _GEO_URL,
            params={"q": place, "limit": 1, "appid": key},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        entry = data[0]
        name = entry.get("name", place)
        country = entry.get("country", "")
        state = entry.get("state", "")
        bits = [b for b in (name, state, country) if b]
        display = ", ".join(bits) if bits else place
        return float(entry["lat"]), float(entry["lon"]), display
    except Exception as e:  # noqa: BLE001
        log.error("_geocode(%r) failed: %s", place, e)
        return None


def _reverse_geocode(lat: float, lon: float):
    """Resolve coordinates to a human label via OpenWeather reverse geocoding.

    Returns a display string, or ``None`` if unavailable. Never raises.
    """
    key = _api_key()
    if not key:
        return None
    try:
        import requests
        resp = requests.get(
            _REVERSE_GEO_URL,
            params={"lat": lat, "lon": lon, "limit": 1, "appid": key},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        entry = data[0]
        name = entry.get("name", "")
        state = entry.get("state", "")
        country = entry.get("country", "")
        bits = [b for b in (name, state, country) if b]
        return ", ".join(bits) if bits else None
    except Exception as e:  # noqa: BLE001
        log.error("_reverse_geocode(%s, %s) failed: %s", lat, lon, e)
        return None


def _parse_latlon(text: str):
    """If ``text`` looks like 'lat,lon', return (lat, lon) floats, else None."""
    s = _clean(text)
    if "," not in s:
        return None
    a, _, b = s.partition(",")
    try:
        lat = float(a.strip())
        lon = float(b.strip())
    except ValueError:
        return None
    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return lat, lon
    return None


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="open_map",
    description=(
        "Open Google Maps in the browser centred on a place, address, "
        "landmark, or 'latitude,longitude' coordinates. Use this when the "
        "user wants to see a location on a map."
    ),
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": (
                    "Place name, full address, landmark, or 'lat,lon' "
                    "coordinates to show on the map."
                ),
            }
        },
        "required": ["location"],
    },
)
def open_map(location=None):
    try:
        place = _clean(location)
        if not place:
            return "Please tell me which place you'd like to see on the map."

        url = f"{_MAPS_SEARCH}&query={urllib.parse.quote(place)}"
        opened = _open_url(url)

        # Add a friendly label if geocoding can verify the place.
        geo = _parse_latlon(place)
        label = place
        if geo is not None:
            rev = _reverse_geocode(geo[0], geo[1])
            if rev:
                label = rev

        if opened:
            return f"Opening the map for {label}."
        return f"Here's the map for {label}: {url}"
    except Exception as e:  # noqa: BLE001
        log.error("open_map failed: %s", e)
        return "Sorry, I couldn't open the map right now."


@tool(
    name="get_directions",
    description=(
        "Open Google Maps directions from an origin to a destination in the "
        "browser. Supports driving, walking, bicycling, and transit modes. "
        "If no origin is given, Google Maps uses the device's current "
        "location."
    ),
    parameters={
        "type": "object",
        "properties": {
            "origin": {
                "type": "string",
                "description": (
                    "Starting point: place, address, or 'lat,lon'. Optional; "
                    "if omitted, the browser's current location is used."
                ),
            },
            "destination": {
                "type": "string",
                "description": "Destination place, address, or 'lat,lon'.",
            },
            "mode": {
                "type": "string",
                "description": (
                    "Travel mode: driving, walking, bicycling, or transit. "
                    "Defaults to driving."
                ),
                "enum": ["driving", "walking", "bicycling", "transit"],
            },
        },
        "required": ["destination"],
    },
)
def get_directions(origin=None, destination=None, mode="driving"):
    try:
        dest = _clean(destination)
        if not dest:
            return "Please tell me where you'd like to go."

        start = _clean(origin)
        travel = _resolve_mode(mode)

        params = {
            "destination": dest,
            "travelmode": travel,
        }
        if start:
            params["origin"] = start

        url = f"{_MAPS_DIR}&" + urllib.parse.urlencode(params)
        opened = _open_url(url)

        if start:
            route = f"from {start} to {dest}"
        else:
            route = f"to {dest}"

        if opened:
            return f"Opening {travel} directions {route}."
        return f"Here are the {travel} directions {route}: {url}"
    except Exception as e:  # noqa: BLE001
        log.error("get_directions failed: %s", e)
        return "Sorry, I couldn't get directions right now."


@tool(
    name="find_nearby",
    description=(
        "Search Google Maps for a type of place (such as restaurants, "
        "pharmacies, ATMs, petrol pumps, hospitals, or coffee shops) near a "
        "given location. If no location is given, searches near the user's "
        "current location."
    ),
    parameters={
        "type": "object",
        "properties": {
            "place_type": {
                "type": "string",
                "description": (
                    "Kind of place to find, e.g. 'restaurants', 'ATM', "
                    "'pharmacy', 'petrol pump', 'coffee shop'."
                ),
            },
            "near": {
                "type": "string",
                "description": (
                    "Place, address, or 'lat,lon' to search around. Optional; "
                    "defaults to the user's current location."
                ),
            },
        },
        "required": ["place_type"],
    },
)
def find_nearby(place_type=None, near=None):
    try:
        kind = _clean(place_type)
        if not kind:
            return "Please tell me what kind of place you're looking for."

        anchor = _clean(near)
        if anchor:
            query = f"{kind} near {anchor}"
            where = f"near {anchor}"
        else:
            # 'near me' is understood by Google Maps and resolves to the
            # browser/device's current location.
            query = f"{kind} near me"
            where = "nearby"

        url = f"{_MAPS_SEARCH}&query={urllib.parse.quote(query)}"
        opened = _open_url(url)

        if opened:
            return f"Searching for {kind} {where}."
        return f"Here are {kind} {where}: {url}"
    except Exception as e:  # noqa: BLE001
        log.error("find_nearby failed: %s", e)
        return "Sorry, I couldn't search for nearby places right now."


@tool(
    name="share_location",
    description=(
        "Produce a shareable Google Maps link for a location (a place name, "
        "address, or 'latitude,longitude'). If no location is given, uses the "
        "configured home/default location. Useful for sharing where you are "
        "or where to meet."
    ),
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": (
                    "Place, address, or 'lat,lon' to share. Optional; "
                    "defaults to the configured home location."
                ),
            }
        },
        "required": [],
    },
)
def share_location(location=None):
    try:
        place = _clean(location) or _default_location()

        # Prefer exact coordinates when we can resolve them, so the link points
        # at a precise pin rather than a fuzzy search.
        coords = _parse_latlon(place)
        label = place
        if coords is None:
            geo = _geocode(place)
            if geo is not None:
                coords = (geo[0], geo[1])
                label = geo[2]

        if coords is not None:
            lat, lon = coords
            query = f"{lat},{lon}"
            url = f"{_MAPS_SEARCH}&query={urllib.parse.quote(query)}"
        else:
            url = f"{_MAPS_SEARCH}&query={urllib.parse.quote(place)}"

        # Notify any connected push/Telegram channel with the link, if wired.
        try:
            ctx.notify(f"Location: {label} - {url}")
        except Exception:
            pass

        return f"Here's the location link for {label}: {url}"
    except Exception as e:  # noqa: BLE001
        log.error("share_location failed: %s", e)
        return "Sorry, I couldn't create a location link right now."
