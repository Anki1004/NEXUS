"""Tiny guarded bridge from the core to the web HUD.

Core modules (brain, voice loop, proactive engine) call these helpers to keep
the HUD live — state changes, conversation text, tool calls — without ever
importing Flask or caring whether the HUD subsystem is running. Every call is
a no-op that can never raise when the HUD is disabled or missing.

Kept separate from ``ui.hud_server`` so the dependency points core -> ui only
through this one lazy seam.
"""
from __future__ import annotations

_hud = None
_hud_failed = False


def _module():
    """Lazily import ui.hud_server once; remember a permanent failure."""
    global _hud, _hud_failed
    if _hud is not None or _hud_failed:
        return _hud
    try:
        from ui import hud_server

        _hud = hud_server
    except Exception:  # noqa: BLE001
        _hud_failed = True
        _hud = None
    return _hud


def hud_state(state: str) -> None:
    """Set the HUD reactor state: idle|listening|thinking|speaking|error."""
    hud = _module()
    if hud is None:
        return
    try:
        hud.push_state(state)
    except Exception:  # noqa: BLE001
        pass


def hud_text(role: str, text: str) -> None:
    """Show a conversation turn on the HUD (role: 'user' | 'nexus')."""
    hud = _module()
    if hud is None:
        return
    try:
        hud.push_text(role, text)
    except Exception:  # noqa: BLE001
        pass


def hud_tool(name: str, args=None, result=None) -> None:
    """Show a tool invocation in the HUD activity feed."""
    hud = _module()
    if hud is None:
        return
    try:
        hud.push_tool(name, args, result)
    except Exception:  # noqa: BLE001
        pass


def hud_event(etype: str, data=None) -> None:
    """Broadcast a generic HUD event (e.g. 'proactive')."""
    hud = _module()
    if hud is None:
        return
    try:
        hud.push_event(etype, data)
    except Exception:  # noqa: BLE001
        pass
