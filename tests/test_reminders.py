"""Tests for tools.reminders — natural-language time parsing (pure functions)."""
from datetime import datetime, timedelta

from tools.reminders import _fmt_duration, parse_duration, parse_when


def test_parse_duration_basic():
    assert parse_duration("5 minutes") == 300
    assert parse_duration("90 seconds") == 90
    assert parse_duration("2h 30m") == 9000
    assert parse_duration("1 hour and 30 minutes") == 5400


def test_parse_duration_words_and_fractions():
    assert parse_duration("an hour and a half") == 5400
    assert parse_duration("half an hour") == 1800
    assert parse_duration("ten minutes") == 600


def test_parse_duration_bare_number_is_minutes():
    assert parse_duration("15") == 900


def test_parse_duration_garbage():
    assert parse_duration("") is None
    assert parse_duration("banana") is None


def test_parse_when_relative():
    now = datetime(2026, 7, 3, 10, 0, 0)
    when = parse_when("in 30 minutes", now=now)
    assert when == now + timedelta(minutes=30)


def test_parse_when_clock_time_rolls_to_tomorrow():
    now = datetime(2026, 7, 3, 20, 0, 0)
    when = parse_when("at 7 pm", now=now)   # 7pm already passed today
    assert when == datetime(2026, 7, 4, 19, 0, 0)


def test_parse_when_tomorrow_morning():
    now = datetime(2026, 7, 3, 20, 0, 0)
    when = parse_when("tomorrow at 9am", now=now)
    assert when == datetime(2026, 7, 4, 9, 0, 0)


def test_parse_when_noon_and_unparseable():
    now = datetime(2026, 7, 3, 8, 0, 0)
    assert parse_when("at noon", now=now) == datetime(2026, 7, 3, 12, 0, 0)
    assert parse_when("whenever you feel like it", now=now) is None


def test_fmt_duration():
    assert _fmt_duration(45) == "45 seconds"
    assert _fmt_duration(300) == "5 minutes"
    assert _fmt_duration(5400) == "1 hour and 30 minutes"
