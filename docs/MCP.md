# MCP (Model Context Protocol) in NEXUS

NEXUS can connect to any MCP server and use its tools automatically — no
per-tool code. This is the same protocol Claude Desktop / Claude Code use, so
the whole MCP ecosystem (filesystem, GitHub, Slack, Postgres, Puppeteer, and
hundreds more) plugs straight in.

## Setup

1. Copy `mcp_servers.example.json` to `mcp_servers.json`.
2. Add your servers (Claude-Desktop format). Each entry:
   - `command` + `args`: how to launch the server (usually `npx -y <pkg> ...`).
   - `env` (optional): environment variables (API tokens, etc.).
   - `disabled: true` to keep an entry but not start it.
3. Start NEXUS. On boot it launches each server, discovers its tools, and
   registers them as `mcp__<server>__<tool>` — the LLM can call them like any
   other tool ("filesystem se mera desktop list karo").

`mcp_servers.json` is gitignored because it can contain server tokens.

## How it works

`tools/mcp_client.py` is a dependency-free JSON-RPC 2.0 stdio client: it does
the MCP `initialize` handshake, `tools/list`, and proxies `tools/call`. Each
MCP tool's JSON-Schema is used directly as the NEXUS tool's parameter schema.
Everything degrades gracefully — a missing config or a server that won't start
just logs a warning; NEXUS keeps running.

Toggle with `MCP_ENABLED` in `.env`; point at a different config with
`MCP_CONFIG=/path/to/config.json`.

## Environment control (lights / AC / devices)

"Ultron controlling the surroundings" needs no new NEXUS code — it's just an
MCP server. Add a smart-home MCP server (e.g. Home Assistant's MCP server) to
`mcp_servers.json`:

```json
"homeassistant": {
  "command": "npx",
  "args": ["-y", "@modelcontextprotocol/server-home-assistant"],
  "env": { "HA_URL": "http://homeassistant.local:8123", "HA_TOKEN": "..." }
}
```

Restart NEXUS and its device tools appear as `mcp__homeassistant__*` — then
"lights band karo" / "AC 24 pe set karo" just work. Same pattern for any
device that ships an MCP server.
