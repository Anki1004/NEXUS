"""Weather tools for NEXUS v5.

Exposes three voice-friendly tools backed by the OpenWeather REST API:

* ``get_weather``  - current conditions for a city.
* ``get_forecast`` - a short multi-day outlook for a city.
* ``get_aqi``      - the current air quality index for a city.

All network work uses ``requests`` against the OpenWeather endpoints and the
``settings.OPENWEATHER_API_KEY`` secret. Every tool catches its own exceptions
and returns a short spoken-friendly string; nothing ever raises out of a tool.
"""
from __future__ import annotations

import requests

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# OpenWeather REST endpoints.
_GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
_AIR_URL = "https://api.openweathermap.org/data/2.5/air_pollution"

_TIMEOUT = 12  # seconds for any single HTTP request

# Fallback city used when the caller does not supply one and no setting exists.
_DEFAULT_CITY = "Delhi"

# Human labels for OpenWeather's 1-5 AQI scale.
_AQI_LABELS = {
    1: "Good",
    2: "Fair",
    3: "Moderate",
    4: "Poor",
    5: "Very Poor",
}


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _api_key() -> str:
    """Return the OpenWeather API key or '' if not configured."""
    try:
        return (ctx.settings.OPENWEATHER_API_KEY or "").strip()
    except Exception:
        # ctx.settings may be unset very early; fall back to the singleton.
        try:
            from config.settings import settings as _s
            return (_s.OPENWEATHER_API_KEY or "").strip()
        except Exception:
            return ""


def _default_city() -> str:
    """Return the configured default city, or the built-in fallback."""
    try:
        city = ctx.settings.get("DEFAULT_CITY", "") or ctx.settings.get("WEATHER_CITY", "")
        if city and str(city).strip():
            return str(city).strip()
    except Exception:
        pass
    return _DEFAULT_CITY


def _resolve_city(city) -> str:
    """Normalise the requested city, falling back to the default when blank."""
    if city is None:
        return _default_city()
    city = str(city).strip()
    return city or _default_city()


def _geocode(city: str, key: str):
    """Resolve a city name to (lat, lon, display_name) via the geocoding API.

    Returns ``None`` if the city could not be found.
    """
    resp = requests.get(
        _GEO_URL,
        params={"q": city, "limit": 1, "appid": key},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return None
    entry = data[0]
    name = entry.get("name", city)
    country = entry.get("country", "")
    display = f"{name}, {country}" if country else name
    return entry["lat"], entry["lon"], display


def _round(value) -> int:
    """Round a numeric value to the nearest int, tolerating None/garbage."""
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return 0


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="get_weather",
    description=(
        "Get the current weather conditions (temperature, feels-like, sky and "
        "humidity) for a city. If no city is given, uses the default city."
    ),
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name, e.g. 'London' or 'New Delhi'. Optional.",
            }
        },
        "required": [],
    },
)
def get_weather(city=None):
    try:
        key = _api_key()
        if not key:
            return "Weather is not configured. Please set an OpenWeather API key."

        place = _resolve_city(city)
        resp = requests.get(
            _WEATHER_URL,
            params={"q": place, "appid": key, "units": "metric"},
            timeout=_TIMEOUT,
        )
        if resp.status_code == 404:
            return f"Sorry, I couldn't find weather for {place}."
        resp.raise_for_status()
        data = resp.json()

        name = data.get("name") or place
        weather_list = data.get("weather") or [{}]
        sky = (weather_list[0].get("description") or "clear sky").strip()
        main = data.get("main", {})
        temp = _round(main.get("temp"))
        feels = _round(main.get("feels_like"))
        humidity = _round(main.get("humidity"))

        return (
            f"It's currently {temp} degrees in {name} with {sky}. "
            f"Feels like {feels} degrees, humidity {humidity} percent."
        )
    except requests.exceptions.Timeout:
        log.error("get_weather timed out")
        return "Sorry, the weather service timed out. Please try again."
    except Exception as e:  # noqa: BLE001
        log.error("get_weather failed: %s", e)
        return "Sorry, I couldn't get the weather right now."


@tool(
    name="get_forecast",
    description=(
        "Get a short multi-day weather forecast for a city (default 3 days). "
        "If no city is given, uses the default city."
    ),
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name. Optional; defaults to the default city.",
            },
            "days": {
                "type": "integer",
                "description": "Number of days to forecast, 1 to 5. Defaults to 3.",
            },
        },
        "required": [],
    },
)
def get_forecast(city=None, days=3):
    try:
        key = _api_key()
        if not key:
            return "Weather is not configured. Please set an OpenWeather API key."

        # Clamp days to the range the free 5-day/3-hour endpoint supports.
        try:
            days = int(days)
        except (TypeError, ValueError):
            days = 3
        days = max(1, min(days, 5))

        place = _resolve_city(city)
        resp = requests.get(
            _FORECAST_URL,
            params={"q": place, "appid": key, "units": "metric"},
            timeout=_TIMEOUT,
        )
        if resp.status_code == 404:
            return f"Sorry, I couldn't find a forecast for {place}."
        resp.raise_for_status()
        data = resp.json()

        name = (data.get("city") or {}).get("name") or place
        entries = data.get("list") or []
        if not entries:
            return f"Sorry, I couldn't get a forecast for {name}."

        # Aggregate the 3-hourly entries into per-day min/max + a midday sky.
        from datetime import datetime

        per_day: dict[str, dict] = {}
        order: list[str] = []
        for item in entries:
            ts = item.get("dt")
            if ts is None:
                continue
            day_key = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            main = item.get("main", {})
            temp = main.get("temp")
            if temp is None:
                continue
            bucket = per_day.get(day_key)
            if bucket is None:
                bucket = {"min": temp, "max": temp, "sky": "", "noon_gap": 99}
                per_day[day_key] = bucket
                order.append(day_key)
            bucket["min"] = min(bucket["min"], temp)
            bucket["max"] = max(bucket["max"], temp)
            # Prefer the sky description nearest local noon for the day label.
            hour = datetime.fromtimestamp(ts).hour
            gap = abs(hour - 12)
            if gap < bucket["noon_gap"]:
                bucket["noon_gap"] = gap
                wl = item.get("weather") or [{}]
                bucket["sky"] = (wl[0].get("description") or "").strip()

        parts: list[str] = []
        for day_key in order[:days]:
            bucket = per_day[day_key]
            label = datetime.strptime(day_key, "%Y-%m-%d").strftime("%A")
            lo = _round(bucket["min"])
            hi = _round(bucket["max"])
            sky = bucket["sky"] or "variable conditions"
            parts.append(f"{label}: {sky}, {lo} to {hi} degrees")

        if not parts:
            return f"Sorry, I couldn't get a forecast for {name}."

        return f"Forecast for {name}. " + ". ".join(parts) + "."
    except requests.exceptions.Timeout:
        log.error("get_forecast timed out")
        return "Sorry, the forecast service timed out. Please try again."
    except Exception as e:  # noqa: BLE001
        log.error("get_forecast failed: %s", e)
        return "Sorry, I couldn't get the forecast right now."


@tool(
    name="get_aqi",
    description=(
        "Get the current air quality index (AQI) and key pollutant levels for "
        "a city. If no city is given, uses the default city."
    ),
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name. Optional; defaults to the default city.",
            }
        },
        "required": [],
    },
)
def get_aqi(city=None):
    try:
        key = _api_key()
        if not key:
            return "Weather is not configured. Please set an OpenWeather API key."

        place = _resolve_city(city)
        # Air pollution endpoint needs coordinates, so geocode first.
        geo = _geocode(place, key)
        if geo is None:
            return f"Sorry, I couldn't find {place} for air quality."
        lat, lon, display = geo

        resp = requests.get(
            _AIR_URL,
            params={"lat": lat, "lon": lon, "appid": key},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()

        records = data.get("list") or []
        if not records:
            return f"Sorry, I couldn't get air quality for {display}."

        record = records[0]
        aqi = (record.get("main") or {}).get("aqi")
        label = _AQI_LABELS.get(aqi, "Unknown")
        comps = record.get("components") or {}
        pm25 = _round(comps.get("pm2_5"))
        pm10 = _round(comps.get("pm10"))

        return (
            f"Air quality in {display} is {label} (AQI {aqi} of 5). "
            f"PM2.5 is {pm25} and PM10 is {pm10} micrograms per cubic meter."
        )
    except requests.exceptions.Timeout:
        log.error("get_aqi timed out")
        return "Sorry, the air quality service timed out. Please try again."
    except Exception as e:  # noqa: BLE001
        log.error("get_aqi failed: %s", e)
        return "Sorry, I couldn't get the air quality right now."
