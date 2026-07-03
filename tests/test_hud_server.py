"""Tests for ui.hud_server — Flask endpoints, CSRF gate, event history."""
import json

import pytest

import ui.hud_server as hud
from core.context import ctx


@pytest.fixture()
def client():
    app = hud._build_app()
    assert app is not None, "Flask must be installed"
    app.testing = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["ok"] is True


def test_index_serves_hud(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"NEXUS" in r.data


def test_vitals_shape(client):
    v = client.get("/vitals").get_json()
    for key in ("cpu_percent", "ram_percent", "providers", "tool_count"):
        assert key in v
    assert isinstance(v["providers"], dict)


# ---------------------------------------------------------------- /command gate
def test_command_rejects_non_json_content_type(client):
    r = client.post("/command", data="text=hi",
                    content_type="application/x-www-form-urlencoded")
    assert r.status_code == 403


def test_command_rejects_foreign_origin(client):
    r = client.post(
        "/command",
        data=json.dumps({"text": "hi"}),
        content_type="application/json",
        headers={"Origin": "http://evil.example.com"},
    )
    assert r.status_code == 403


def test_command_rejects_foreign_referer(client):
    r = client.post(
        "/command",
        data=json.dumps({"text": "hi"}),
        content_type="application/json",
        headers={"Referer": "http://evil.example.com/page"},
    )
    assert r.status_code == 403


def test_command_empty_text_is_friendly(client, monkeypatch):
    monkeypatch.setattr(ctx, "brain", None, raising=False)
    r = client.post("/command", data=json.dumps({"text": ""}),
                    content_type="application/json")
    assert r.status_code == 200
    assert "reply" in r.get_json()


def test_command_routes_to_brain(client, monkeypatch):
    class FakeBrain:
        def handle(self, text, lang):
            return f"handled:{text}:{lang}"

    monkeypatch.setattr(ctx, "brain", FakeBrain(), raising=False)
    r = client.post(
        "/command",
        data=json.dumps({"text": "kya haal hai bhai"}),
        content_type="application/json",
        headers={"Origin": f"http://127.0.0.1:{hud._bound_port}"},
    )
    body = r.get_json()
    assert body["reply"].startswith("handled:kya haal hai bhai")
    assert body["lang"] == "hi"          # hinglish detected


def test_command_brain_not_ready(client, monkeypatch):
    monkeypatch.setattr(ctx, "brain", None, raising=False)
    r = client.post("/command", data=json.dumps({"text": "hello"}),
                    content_type="application/json")
    assert "starting up" in r.get_json()["reply"]


# ---------------------------------------------------------------- event history
def test_push_state_validates_and_dedupes():
    hud.push_state("thinking")
    hud.push_state("speaking")
    hud.push_state("bogus-state")        # invalid -> coerced to idle
    assert hud._current_state == "idle"
    with hud._history_lock:
        states = [e for e in hud._history if e.get("type") == "state"]
    assert len(states) == 1              # only the latest state is replayed


def test_push_text_role_aliases():
    hud.push_text("you", "hello from the user")
    with hud._history_lock:
        ev = [e for e in hud._history if e.get("type") == "text"][-1]
    assert ev["role"] == "user"


def test_push_tool_and_event_are_jsonable():
    hud.push_tool("get_weather", {"city": "Mumbai"}, result=object())
    hud.push_event("proactive", "New email from Test")
    with hud._history_lock:
        tool = [e for e in hud._history if e.get("type") == "tool"][-1]
        pro = [e for e in hud._history if e.get("type") == "proactive"][-1]
    json.dumps(tool)                     # must not raise
    assert pro["data"] == "New email from Test"


def test_hud_link_bridge_reaches_server():
    from core.hud_link import hud_state, hud_text

    hud_state("listening")
    assert hud._current_state == "listening"
    hud_text("nexus", "bridge works")
    with hud._history_lock:
        ev = [e for e in hud._history if e.get("type") == "text"][-1]
    assert ev["text"] == "bridge works"
    hud_state("idle")
