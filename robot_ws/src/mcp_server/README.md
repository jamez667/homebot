# mcp_server

MCP server exposing homebot capabilities as tools to remote MCP clients
(Claude Desktop, mcp-inspector, etc.) over HTTP.

## What it does

Hosts a streamable-HTTP MCP server on `0.0.0.0:8765`. Tools:

| Tool         | Purpose                                                                                    |
|--------------|--------------------------------------------------------------------------------------------|
| `eye_state`  | Set eye animation state (idle/listening/thinking/speaking/happy/confused/asleep/error)     |
| `eye_look`   | Aim eyes at angle (-180..180 deg)                                                          |
| `eye_blink`  | Trigger one blink                                                                          |
| `eye_color`  | Set iris color (#RRGGBB)                                                                   |
| `ask`        | LLM (Gemini online / Ollama local with auto-fallback)                                      |
| `say`        | TTS via Kokoro; returns WAV path                                                           |
| `drive`      | Publish `/cmd_vel` for a duration, then stop. Clamped to ±0.5 m/s, ±1.5 rad/s, ≤5 s        |
| `health`     | Subsystem reachability snapshot                                                            |

Eye commands go directly via UDP to `homeeyes.local:5005` (matches the
eye renderer's wire protocol). LLM/TTS round-trip over the existing
ROS topics so the model is loaded once in those service nodes, not
duplicated here.

## Run

Needs the LLM and TTS service nodes already running (the MCP server
delegates to them via ROS topics):

```bash
# in three terminals, or background them:
ros2 run voice llm_service_node
ros2 run voice tts_service_node
ros2 run mcp_server mcp_server
```

The Gemini key is read from the environment. Recommended location:
`~/.config/homebot/env` with `GEMINI_API_KEY=...`, sourced from
`~/.bashrc`. If unset, the LLM service falls back to local Ollama.

To verify it's listening:

```bash
ss -ltn | grep 8765
curl -i http://127.0.0.1:8765/mcp   # 405; protocol is POST, but 405 confirms the route is alive
```

## Connect from Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`
(macOS) or the equivalent on your platform:

```json
{
  "mcpServers": {
    "homebot": {
      "url": "http://192.168.0.171:8765/mcp"
    }
  }
}
```

Replace the IP with the Jetson's address on your wifi
(`ip -brief addr show` on the Jetson shows it; right now it's
`192.168.0.171`). Restart Claude Desktop; the homebot tools appear.

## Memory

The server itself is light — ~80 MB. Memory cost lives in the LLM/TTS
service nodes it talks to. With Gemini for online LLM, the only large
local model loaded is Kokoro (~530 MB) plus optionally Whisper for STT
(~225 MB). Free RAM in steady state: ~4–5 GB on this Jetson.

## Limits and v0 caveats

- Single in-flight request per service (LLM, TTS): tool calls serialize
  on a per-service Lock. Fine for one client; would need request IDs
  to support concurrent callers.
- No auth. Anyone on the LAN can issue commands. Intended for a
  trusted home network. Add a token via FastMCP middleware later if
  needed.
- `say` writes a WAV but doesn't play it — there is no audio-output
  node yet. Downstream consumer reads the path.
- `drive` blocks the tool thread for the duration. With FastMCP's
  thread pool this doesn't block other tools.
