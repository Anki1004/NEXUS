"""Integration tests for the MCP client, using the bundled mock MCP server.

Self-contained: spawns tests/_mock_mcp_server.py with the current Python, so no
node/npx or network needed. Verifies connect -> tools/list -> tools/call and
graceful degradation (bad command, missing config).
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOCK = os.path.join(ROOT, "tests", "_mock_mcp_server.py")


@pytest.fixture()
def server():
    from tools.mcp_client import _McpServer

    srv = _McpServer("mock", sys.executable, [MOCK], None, None)
    assert srv.start(timeout=30), "mock MCP server failed to start"
    yield srv
    srv.stop()


def test_handshake_and_list(server):
    tools = server.list_tools()
    names = {t["name"] for t in tools}
    assert {"echo", "add"} <= names
    # schema passes through unchanged (JSON Schema == our tool params)
    add = next(t for t in tools if t["name"] == "add")
    assert add["inputSchema"]["properties"].keys() >= {"a", "b"}


def test_call_echo(server):
    assert server.call_tool("echo", {"text": "hi"}) == "echo: hi"


def test_call_add(server):
    assert server.call_tool("add", {"a": 2, "b": 40}) == "42"


def test_unknown_tool_is_graceful(server):
    out = server.call_tool("does_not_exist", {})
    assert "error" in out.lower()


def test_register_into_registry(server):
    from core.registry import registry
    from tools.mcp_client import _register_server_tools

    n = _register_server_tools(server)
    assert n == 2
    assert registry.get("mcp__mock__echo") is not None
    # call through the registry exactly as the agent would
    assert registry.call("mcp__mock__echo", {"text": "x"}) == "echo: x"
    assert registry.call("mcp__mock__add", {"a": 1, "b": 2}) == "3"


def test_bad_command_degrades_gracefully():
    from tools.mcp_client import _McpServer

    srv = _McpServer("nope", "this_binary_does_not_exist_12345", [], None, None)
    assert srv.start(timeout=5) is False  # logged + False, never raises


def test_missing_config_returns_cleanly(monkeypatch, tmp_path):
    import tools.mcp_client as mc

    monkeypatch.setattr(mc, "_config_path", lambda: str(tmp_path / "nope.json"))
    out = mc.load_mcp_servers()
    assert "no MCP config" in out
