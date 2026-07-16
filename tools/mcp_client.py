"""Model Context Protocol (MCP) client for NEXUS v5.

Lets NEXUS connect to any MCP server (filesystem, GitHub, Slack, a home-grown
one, ...) and expose ITS tools to the LLM as ordinary NEXUS tools — no per-tool
code. Servers are declared in an mcp_servers.json config (Claude-Desktop
format). Everything degrades gracefully: a missing config or a server that
won't start just logs a warning; NEXUS keeps running.

A minimal, dependency-free JSON-RPC 2.0 stdio client (no `mcp` SDK needed): a
reader thread drains the server's stdout into per-id response slots, so calls
are synchronous and thread-safe — a good fit for NEXUS's tool contract
(sync ``func(**kwargs) -> str``, never raises).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from core.registry import registry, Tool
from core.logger import get_logger

log = get_logger(__name__)

_PROTOCOL_VERSION = "2024-11-05"
_servers: list["_McpServer"] = []


class _McpServer:
    def __init__(self, name: str, command: str, args: list, env: dict | None, cwd: str | None):
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env
        self.cwd = cwd
        self.proc: subprocess.Popen | None = None
        self._id = 0
        self._id_lock = threading.Lock()
        self._pending: dict[int, dict] = {}
        self._events: dict[int, threading.Event] = {}
        self._write_lock = threading.Lock()
        self._alive = False

    # -- transport --------------------------------------------------------- #
    def _next_id(self) -> int:
        with self._id_lock:
            self._id += 1
            return self._id

    def _send(self, msg: dict) -> None:
        line = json.dumps(msg) + "\n"
        with self._write_lock:
            assert self.proc and self.proc.stdin
            self.proc.stdin.write(line)
            self.proc.stdin.flush()

    def _reader(self) -> None:
        assert self.proc and self.proc.stdout
        for raw in self.proc.stdout:
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                continue  # non-JSON server chatter -> ignore
            mid = msg.get("id")
            if mid is not None and mid in self._events:
                self._pending[mid] = msg
                self._events[mid].set()
            # notifications / server-initiated messages are ignored (we don't
            # advertise sampling/roots capabilities)
        self._alive = False

    def _request(self, method: str, params: dict | None, timeout: float) -> dict:
        mid = self._next_id()
        ev = threading.Event()
        self._events[mid] = ev
        try:
            self._send({"jsonrpc": "2.0", "id": mid, "method": method,
                        "params": params or {}})
            if not ev.wait(timeout):
                raise TimeoutError(f"MCP '{self.name}' {method} timed out")
            resp = self._pending.pop(mid, {})
            if "error" in resp:
                raise RuntimeError(str(resp["error"])[:300])
            return resp.get("result", {})
        finally:
            self._events.pop(mid, None)
            self._pending.pop(mid, None)

    def _notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    # -- lifecycle --------------------------------------------------------- #
    def start(self, timeout: float = 30.0) -> bool:
        env = dict(os.environ)
        if self.env:
            env.update({k: str(v) for k, v in self.env.items()})
        cnw = 0x08000000 if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=env, cwd=self.cwd, creationflags=cnw,
            )
        except Exception as e:  # noqa: BLE001
            log.warning("MCP '%s' failed to launch (%s): %s", self.name, self.command, str(e)[:160])
            return False
        self._alive = True
        threading.Thread(target=self._reader, name=f"mcp-{self.name}", daemon=True).start()
        try:
            self._request("initialize", {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "NEXUS", "version": "5"},
            }, timeout)
            self._notify("notifications/initialized")
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("MCP '%s' handshake failed: %s", self.name, str(e)[:160])
            self.stop()
            return False

    def list_tools(self, timeout: float = 15.0) -> list:
        result = self._request("tools/list", {}, timeout)
        return result.get("tools", []) or []

    def call_tool(self, tool_name: str, arguments: dict, timeout: float = 120.0) -> str:
        if not self._alive:
            return f"MCP server '{self.name}' is not running."
        try:
            result = self._request("tools/call",
                                   {"name": tool_name, "arguments": arguments or {}}, timeout)
        except Exception as e:  # noqa: BLE001
            return f"MCP '{self.name}.{tool_name}' error: {str(e)[:200]}"
        # MCP returns content = [{type:"text", text:...}, ...]; join the text.
        parts = []
        for block in (result.get("content") or []):
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "text" in block:
                    parts.append(str(block["text"]))
        out = "\n".join(p for p in parts if p).strip()
        if result.get("isError"):
            return f"(tool reported an error) {out}"[:1500]
        return out[:2000] or "(no output)"

    def stop(self) -> None:
        self._alive = False
        try:
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass


def _register_server_tools(server: _McpServer) -> int:
    """Register each MCP tool as a NEXUS tool named mcp__<server>__<tool>."""
    try:
        tools = server.list_tools()
    except Exception as e:  # noqa: BLE001
        log.warning("MCP '%s' tools/list failed: %s", server.name, str(e)[:160])
        return 0
    count = 0
    for t in tools:
        tname = t.get("name")
        if not tname:
            continue
        full = f"mcp__{server.name}__{tname}"
        desc = (t.get("description") or f"{tname} (via MCP server {server.name})")[:1024]
        schema = t.get("inputSchema") or {"type": "object", "properties": {}}

        def _make(_srv, _tname):
            def _proxy(**kwargs):
                return _srv.call_tool(_tname, kwargs)
            return _proxy

        registry.register(Tool(name=full, description=f"[MCP:{server.name}] {desc}",
                               parameters=schema, func=_make(server, tname)))
        # Always offer MCP tools to the LLM (they won't match keyword scoring).
        try:
            from core import registry as _regmod
            if full not in _regmod._CORE_TOOLS:
                _regmod._CORE_TOOLS.append(full)
        except Exception:
            pass
        count += 1
    return count


def _config_path() -> str:
    try:
        from core.context import ctx
        override = getattr(ctx.settings, "MCP_CONFIG", "") if ctx.settings else ""
    except Exception:
        override = ""
    if override and os.path.isfile(override):
        return override
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "mcp_servers.json")


def load_mcp_servers() -> str:
    """Read the config, start each server, register its tools. Returns a summary."""
    try:
        from core.context import ctx
        if ctx.settings is not None and not getattr(ctx.settings, "MCP_ENABLED", True):
            return "MCP disabled."
    except Exception:
        pass
    path = _config_path()
    if not os.path.isfile(path):
        log.info("No MCP config at %s — skipping MCP.", path)
        return "no MCP config"
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:  # noqa: BLE001
        log.warning("MCP config unreadable: %s", e)
        return "MCP config unreadable"
    servers = cfg.get("mcpServers") or cfg.get("servers") or {}
    started, total_tools = 0, 0
    for name, spec in servers.items():
        if spec.get("disabled"):
            continue
        srv = _McpServer(
            name=str(name),
            command=spec.get("command", ""),
            args=spec.get("args", []),
            env=spec.get("env"),
            cwd=spec.get("cwd"),
        )
        if not srv.command:
            continue
        if srv.start():
            n = _register_server_tools(srv)
            if n:
                _servers.append(srv)
                started += 1
                total_tools += n
                log.info("MCP '%s' connected: %d tools.", name, n)
            else:
                srv.stop()
    return f"MCP: {started} server(s), {total_tools} tool(s)."


# Loaded by tools/__init__ after the built-in modules.
if __name__ != "__main__":
    try:
        summary = load_mcp_servers()
        log.info(summary)
    except Exception as e:  # noqa: BLE001
        log.warning("MCP load skipped: %s", e)
