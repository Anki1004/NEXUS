"""Shared pytest fixtures for the NEXUS test suite."""
from __future__ import annotations

import sys
from pathlib import Path

# Make `import core...` work no matter how pytest is invoked.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest  # noqa: E402


@pytest.fixture()
def tmp_memory(tmp_path, monkeypatch):
    """A real Memory instance whose vault lives in a temp dir."""
    monkeypatch.setenv("OBSIDIAN_VAULT", str(tmp_path / "vault"))
    from core.memory import Memory

    return Memory(tmp_path)
