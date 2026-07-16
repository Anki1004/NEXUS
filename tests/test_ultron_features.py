"""Tests for the Ultron-batch features: swarm, self-review, monitors."""
from __future__ import annotations

import os

import pytest


class _FakeBrain:
    def __init__(self):
        self.calls = []

    def handle(self, text, lang="hi"):
        self.calls.append(text)
        return f"did:{text}"


@pytest.fixture()
def brain(monkeypatch):
    from core.context import ctx
    fb = _FakeBrain()
    monkeypatch.setattr(ctx, "brain", fb)
    return fb


# ---- swarm ----------------------------------------------------------------
def test_parallel_tasks_runs_all(brain):
    from tools.swarm import parallel_tasks
    out = parallel_tasks(["task one", "task two", "task three"])
    assert set(brain.calls) == {"task one", "task two", "task three"}
    assert "3 kaam" in out
    assert "did:task one" in out


def test_parallel_tasks_single(brain):
    from tools.swarm import parallel_tasks
    out = parallel_tasks(["only one"])
    assert out == "did:only one"


def test_parallel_tasks_empty(brain):
    from tools.swarm import parallel_tasks
    assert "List do" in parallel_tasks([])


# ---- self-review ----------------------------------------------------------
def test_self_review_parses_failures(monkeypatch):
    import tools.self_improve as si
    fake_log = [
        "2026-07-16 [ERROR] core.registry: Tool 'open_app' failed: boom\n",
        "2026-07-16 [ERROR] core.registry: Tool 'open_app' failed: boom2\n",
        "2026-07-16 [WARNING] core.llm: Provider 'cerebras' failed: 429\n",
        "2026-07-16 [ERROR] x: Traceback (most recent call last):\n",
    ]
    monkeypatch.setattr(si, "_recent_lines", lambda n=4000: fake_log)
    out = si.self_review()
    assert "open_app x2" in out
    assert "cerebras" in out
    assert "traceback" in out.lower()


def test_self_review_clean(monkeypatch):
    import tools.self_improve as si
    monkeypatch.setattr(si, "_recent_lines", lambda n=4000: ["2026 [INFO] all good\n"])
    assert "saaf" in si.self_review().lower() or "theek" in si.self_review().lower()


# ---- monitors -------------------------------------------------------------
def test_monitor_folder_new_fires(tmp_path, monkeypatch, brain):
    import tools.monitors as mon
    store = tmp_path / "monitors.json"
    monkeypatch.setattr(mon, "_path", lambda: str(store))

    folder = tmp_path / "watch"
    folder.mkdir()
    (folder / "a.txt").write_text("x")

    r = mon.add_monitor("dl", "folder_new", str(folder), "organize the folder")
    assert "set" in r.lower()

    # first check = baseline (no fire)
    assert mon.check_monitors() == []
    # add a new file -> should fire the action
    (folder / "b.txt").write_text("y")
    fired = mon.check_monitors()
    assert len(fired) == 1
    assert fired[0][0] == "dl"
    assert "organize the folder" in brain.calls

    # list + remove
    assert "dl" in mon.list_monitors()
    assert "band" in mon.remove_monitor("dl")
    assert mon.check_monitors() == []


def test_monitor_time_fires_once(tmp_path, monkeypatch, brain):
    import tools.monitors as mon
    monkeypatch.setattr(mon, "_path", lambda: str(tmp_path / "m.json"))
    mon.add_monitor("brief", "time", "09:00", "briefing do")
    fired = mon.check_monitors(force_time="09:00")
    assert len(fired) == 1
    # same day, same time -> must NOT fire again
    assert mon.check_monitors(force_time="09:00") == []


def test_add_monitor_validation(tmp_path, monkeypatch, brain):
    import tools.monitors as mon
    monkeypatch.setattr(mon, "_path", lambda: str(tmp_path / "m.json"))
    assert "folder nahi mila" in mon.add_monitor("x", "folder_new", str(tmp_path / "nope"), "do x").lower()
    assert "hh:mm" in mon.add_monitor("x", "time", "notatime", "do x").lower()
