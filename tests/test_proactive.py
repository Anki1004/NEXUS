"""Tests for core.proactive — watcher logic with all I/O faked."""
import sys
import time
import types
from datetime import datetime
from types import SimpleNamespace

import pytest

import core.proactive as proactive
from core.proactive import ProactiveEngine


@pytest.fixture()
def engine(tmp_path):
    settings = SimpleNamespace(
        DATA_DIR=tmp_path,
        PROACTIVE=True,
        PROACTIVE_GMAIL=True,
        PROACTIVE_BATTERY=True,
        PROACTIVE_BRIEFING=True,
        PROACTIVE_IDLE=True,
        GMAIL_CHECK_MIN=5.0,
        MORNING_BRIEFING_HOUR=8,
        BREAK_AFTER_MIN=10.0,
        HOME_CITY="",
    )
    eng = ProactiveEngine(settings)
    eng.said = []
    eng.announce = lambda text, lang="en": eng.said.append(text)
    return eng


# ---------------------------------------------------------------- battery
def _fake_psutil(percent, plugged):
    mod = types.ModuleType("psutil")
    mod.sensors_battery = lambda: SimpleNamespace(
        percent=percent, power_plugged=plugged
    )
    return mod


def test_battery_warns_once_per_level(engine, monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(18, False))
    engine._check_battery()
    engine._check_battery()
    assert len(engine.said) == 1 and "18 percent" in engine.said[0]

    # Dropping to critical fires the second, more urgent warning.
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(9, False))
    engine._check_battery()
    assert len(engine.said) == 2 and "critically" in engine.said[1].lower()


def test_battery_reset_when_plugged(engine, monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(15, False))
    engine._check_battery()
    assert len(engine.said) == 1
    # Charging clears the warning latch, so the next discharge warns again.
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(50, True))
    engine._check_battery()
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(19, False))
    engine._check_battery()
    assert len(engine.said) == 2


# ---------------------------------------------------------------- gmail
class _Exec:
    def __init__(self, data):
        self._data = data

    def execute(self):
        return self._data


class _FakeService:
    """Mimics the tiny slice of the Gmail API the watcher touches."""

    def __init__(self, ids):
        self.ids = ids

    def users(self):
        return self

    def messages(self):
        return self

    def list(self, **kw):
        return _Exec({"messages": [{"id": i} for i in self.ids]})

    def get(self, userId, id, format, metadataHeaders):  # noqa: A002
        return _Exec(
            {"payload": {"headers": [
                {"name": "From", "value": f"Sender <{id}@example.com>"},
                {"name": "Subject", "value": f"Subject {id}"},
            ]}}
        )


def test_gmail_seeds_silently_then_announces_new(engine, monkeypatch):
    svc = _FakeService(["a", "b"])
    monkeypatch.setattr(engine, "_gmail_service", lambda: svc)

    engine._check_gmail()                    # first pass: seed, say nothing
    assert engine.said == []

    engine._next_gmail_check = 0             # force the next poll
    svc.ids = ["a", "b", "c"]                # one new mail arrives
    engine._check_gmail()
    assert len(engine.said) == 1
    assert "Sender" in engine.said[0] and "Subject c" in engine.said[0]

    # Already-announced ids never repeat.
    engine._next_gmail_check = 0
    engine._check_gmail()
    assert len(engine.said) == 1


def test_gmail_skips_without_service(engine, monkeypatch):
    monkeypatch.setattr(engine, "_gmail_service", lambda: None)
    engine._check_gmail()
    assert engine.said == []


# ---------------------------------------------------------------- briefing
class _FixedDatetime(datetime):
    _now = datetime(2026, 7, 3, 9, 30, 0)

    @classmethod
    def now(cls, tz=None):
        return cls._now


def test_briefing_fires_once_per_day(engine, monkeypatch):
    monkeypatch.setattr(proactive, "datetime", _FixedDatetime)
    monkeypatch.setattr(engine, "_build_briefing", lambda now: "the briefing")
    engine._check_briefing()
    engine._check_briefing()
    assert engine.said == ["the briefing"]
    assert engine._state["last_briefing_date"] == "2026-07-03"


def test_briefing_respects_window(engine, monkeypatch):
    class Night(_FixedDatetime):
        _now = datetime(2026, 7, 3, 23, 0, 0)

    monkeypatch.setattr(proactive, "datetime", Night)
    engine._check_briefing()
    assert engine.said == []


# ---------------------------------------------------------------- idle nudge
def test_idle_nudge_after_continuous_use(engine, monkeypatch):
    monkeypatch.setattr(engine, "_input_idle_seconds", lambda: 5.0)
    engine._activity_start = time.time() - 700   # >10 min of continuous use
    engine._check_idle()
    assert len(engine.said) == 1 and "break" in engine.said[0].lower()
    # The clock restarts after nudging - no immediate second nudge.
    engine._check_idle()
    assert len(engine.said) == 1


def test_idle_clock_resets_when_away(engine, monkeypatch):
    monkeypatch.setattr(engine, "_input_idle_seconds", lambda: 9999.0)
    engine._activity_start = time.time() - 700
    engine._check_idle()
    assert engine.said == [] and engine._activity_start is None


def test_input_idle_seconds_returns_sane_value():
    idle = ProactiveEngine._input_idle_seconds()
    assert idle is None or idle >= 0.0
