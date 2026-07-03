"""Tests for config.settings env readers."""
from config.settings import Settings, _split_csv


def test_bool_reader(monkeypatch):
    monkeypatch.setenv("X_BOOL", "true")
    assert Settings._b("X_BOOL", False) is True
    monkeypatch.setenv("X_BOOL", "0")
    assert Settings._b("X_BOOL", True) is False
    monkeypatch.setenv("X_BOOL", "YES")
    assert Settings._b("X_BOOL", False) is True
    monkeypatch.delenv("X_BOOL", raising=False)
    assert Settings._b("X_BOOL", True) is True   # default when absent
    monkeypatch.setenv("X_BOOL", "   ")
    assert Settings._b("X_BOOL", False) is False  # blank -> default


def test_float_reader(monkeypatch):
    monkeypatch.setenv("X_FLOAT", "7.5")
    assert Settings._f("X_FLOAT", 1.0) == 7.5
    monkeypatch.setenv("X_FLOAT", "not-a-number")
    assert Settings._f("X_FLOAT", 3.0) == 3.0
    monkeypatch.delenv("X_FLOAT", raising=False)
    assert Settings._f("X_FLOAT", 2.5) == 2.5


def test_int_reader(monkeypatch):
    monkeypatch.setenv("X_INT", "42")
    assert Settings._i("X_INT", 0) == 42
    monkeypatch.setenv("X_INT", "oops")
    assert Settings._i("X_INT", 9) == 9


def test_csv_split():
    assert _split_csv("a, b ,c,,") == ["a", "b", "c"]
    assert _split_csv("") == []


def test_settings_has(monkeypatch):
    s = Settings()
    assert s.has("WAKE_WORD")           # non-empty string default
    assert not s.has("NO_SUCH_SETTING")
