# mcp_server

MCP server exposing homebot capabilities as tools to remote MCP clients
(Claude Desktop, mcp-inspector, etc.) over HTTP.

## What it does

Hosts a streamable-HTTP MCP server on `0.0.0.0:8765`. Tools:

| Tool         | Purpose                                                                                    |
|--------------|--------------------------------------------------------------------------------------------|
| `chat`       | Natural-language entry point. Routes through always-loaded local 3B; tools dispatched directly, hard questions escalated to Gemini |
| `eye_state`  | Set eye animation state (idle/listening/thinking/speaking/happy/confused/asleep/error)     |
| `eye_look`   | Aim eyes at angle (-180..180 deg)                                                          |
| `eye_blink`  | Trigger one blink                                                                          |
| `eye_color`  | Set iris color (#RRGGBB)                                                                   |
| `ask`        | Direct LLM call, no routing (Gemini online / Ollama local with auto-fallback)              |
| `say`        | TTS via Kokoro; returns WAV path                                                           |
| `drive`      | Publish `/cmd_vel` for a duration, then stop. Clamped to ±0.5 m/s, ±1.5 rad/s, ≤5 s        |
| `health`     | Subsystem reachability snapshot                                                            |

## chat() architecture (the cascade)

`chat(message)` is the natural-language entry point. It bypasses the
LLM service and calls Ollama's `/api/chat` directly with native
tool-calling so the local model places arguments correctly.

```
user message
   ↓
local Qwen 2.5 3B (always loaded, keep_alive=-1)
 │ Ollama tool-calling API. The model picks one of:
 │
 ├── tool_call: eye_state / eye_look / eye_blink / eye_color / say / drive
 │      → dispatched server-side, result returned
 │
 ├── tool_call: escalate(rephrased)
 │      → forward to Gemini via /llm/request (provider=online)
 │      → on cloud failure, re-ask local without tools as fallback
 │
 └── plain content
        → returned as the answer
        → if content looks like an unhandled escalation cue
          ("Escalate", "I don't know", very short on a long question)
          we promote to a Gemini call; otherwise it's the final answer
```

Stateless for v0 — no conversation history is fed back to the model.
Including past `[ran tool(...)]` summaries confused the 3B into echoing
the format as plain text. Will reintroduce as proper `tool_calls`/`tool`-
role messages later.

### Known small-model quirks

- The local 3B sometimes uses `say(text)` instead of just answering, so
  simple math gets spoken aloud. Functional, occasionally surprising.
- `escalate` is an explicit tool the model picks; sometimes the model
  has enough confidence to answer instead. Hard questions still
  *usually* hit Gemini, but not 100%.
- Tool descriptions matter. `eye_state` is currently nudged to win on
  emotional words and lose to `eye_look` on direction-of-gaze.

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

The server itself is light — ~80 MB. With the cascade `chat` flow, the
voice-side residents are:

| Component                            | RSS    |
|--------------------------------------|-------:|
| qwen2.5:3b (always loaded, local)    | 2.4 GB |
| Kokoro (TTS)                          | 0.5 GB |
| Whisper base.en int8 (STT)            | 0.2 GB |
| MCP server                            | 0.1 GB |
| baseline (system + this session)      | 2.0 GB |

Total used ~5.2 GB of 7.4 GB → ~2.2 GB free for a future small VLM.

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
