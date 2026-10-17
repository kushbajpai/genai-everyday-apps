# Lab: Talking to Your MCP Server on the Wire, Then Letting Claude Drive It

In this lab you start the module's MCP server as a subprocess, speak raw JSON-RPC 2.0 to it, repeat the session through the official SDK over both stdio and Streamable HTTP, connect an LLM client (Claude, scripted offline or live) that calls the server's tools, and finally run the hierarchical analytics team. Every step runs **offline with no API key**. The `--live` flags switch to the real `claude-opus-5-5`.

## Lab Goals and Setup

By the end you will have:

1. Watched every frame of an MCP session (`initialize` → `notifications/initialized` → `tools/list` → `tools/call`) and seen the difference between a **tool error** and a **protocol error**.
2. Driven the same server with `mcp.Client` over stdio and Streamable HTTP, and seen protocol-version negotiation pick different revisions.
3. Bridged MCP tools into Claude tool definitions and run a tool-use loop whose `tools/call` frames you can read.
4. Run the Supervisor → DataEngineer / ReportWriter team, including a SQL self-correction.

Setup, from the repository root:

```bash
pip install -r modules/m09_multi_agent_mcp/requirements.txt   # anthropic>=1.15, mcp>=2.2,<3, pydantic, pytest, anyio
cd modules/m09_multi_agent_mcp
python -m pytest tests -q                                     # sanity check: all green, fully offline
```

Every lab script imports `labs/_bootstrap.py`, which puts `src/` on `sys.path`, so run them as `python labs/<lab>.py` from the module directory. Labs that need data create a fresh seeded SQLite warehouse in a temp directory (240 orders, 4 regions, 5 products, seed 7). The numbers below are deterministic.

You can also run the server by hand to see that it really is a standalone program:

```bash
PYTHONPATH=src python -m m09_multi_agent_mcp.mcp_server --db /tmp/sales.db --seed-db \
    --repo-root labs/sample_repo
```

It now waits silently on stdin. Paste this line and press Enter; one JSON line comes back on stdout. Ctrl-D closes stdin, and the server exits.

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"me","version":"0"}}}
```

## Step 1: Raw JSON-RPC Handshake over stdio

```bash
python labs/lab01_raw_jsonrpc.py          # add --full to print frames untruncated
```

**Inputs the script sends** (beyond the handshake):

| # | method | params |
|---|---|---|
| 3 | `tools/call` | `{"name":"query_database","arguments":{"sql":"SELECT name FROM regions WHERE id IN (?, ?) ORDER BY id","params":[1,4]}}` |
| 4 | `tools/call` | `{"name":"query_database","arguments":{"sql":"DROP TABLE orders"}}` |
| 5 | `tools/call` | `{"name":"read_repo_file","arguments":{"path":"../../../../etc/passwd"}}` |
| 6 | `tools/destroy` | none |

**Expected output** (frames truncated at 200 characters; the `(+N chars)` count on frame `id:3` can vary by a couple of characters because the result includes `elapsed_ms`):

```text
== 1. lifecycle: initialize -> notifications/initialized
-> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"m09-raw-client","version":"1.0.0"}}}
<- {"jsonrpc":"2.0","id":1,"result":{"capabilities":{"experimental":{},"prompts":{"listChanged":false},"resources":{"listChanged":false,"subscribe":false},"tools":{"listChanged":false}},"instructions":"O...(+300 chars)
-> {"jsonrpc":"2.0","method":"notifications/initialized"}
   negotiated 2025-11-25 with m09-ops-server 1.0.0
== 2. discovery: tools/list
-> {"jsonrpc":"2.0","id":2,"method":"tools/list"}
<- {"jsonrpc":"2.0","id":2,"result":{"tools":[{"annotations":{"destructiveHint":false,"idempotentHint":true,"openWorldHint":false,"readOnlyHint":true},"description":"Report host platform, Python version,...(+6924 chars)
   7 tools: system_diagnostics, disk_usage, list_tables, query_database, list_repo_files, read_repo_file, search_repo
== 3. tools/call query_database (parameterized)
-> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"query_database","arguments":{"sql":"SELECT name FROM regions WHERE id IN (?, ?) ORDER BY id","params":[1,4]}}}
<- {"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"{\n  \"columns\": [\n    \"name\"\n  ],\n  \"rows\": [\n    [\n      \"North America\"\n    ],\n    [\n      \"LATAM\"\n    ]\n  ],\n  \"row_count...(+223 chars)
   isError=False rows=[['North America'], ['LATAM']]
== 4. tools/call with a write statement -> tool error (isError), not protocol error
-> {"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"query_database","arguments":{"sql":"DROP TABLE orders"}}}
<- {"jsonrpc":"2.0","id":4,"result":{"content":[{"text":"Error executing tool query_database: QueryRejectedError: only read-only SELECT statements are allowed (not authorized)","type":"text"}],"isError":...(+6 chars)
   isError=True
== 5. tools/call escaping the repo root -> tool error
-> {"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"read_repo_file","arguments":{"path":"../../../../etc/passwd"}}}
<- {"jsonrpc":"2.0","id":5,"result":{"content":[{"text":"Error executing tool read_repo_file: path escapes the repository root: '../../../../etc/passwd'","type":"text"}],"isError":true}}
   isError=True
== 6. unknown method -> JSON-RPC protocol error
-> {"jsonrpc":"2.0","id":6,"method":"tools/destroy"}
<- {"jsonrpc":"2.0","id":6,"error":{"code":-32601,"message":"Method not found","data":"tools/destroy"}}
   JsonRpcError code=-32601 message='Method not found'
== server exited; 13 frames exchanged
```

**What to notice:**

- **13 frames**: six requests, six responses, one notification. `notifications/initialized` has **no `id`** and gets no reply.
- **The server, not the client, picked the protocol version.** The client offered `2025-11-25`, the server accepted it, and the client checked it against its supported set.
- **Frames 4 and 5 are successful JSON-RPC responses** (`result`) whose *tool* failed (`isError: true`). The text is meant for the model to read and correct itself. Frame 6 is a **protocol** failure (`error`, code -32601), meant for the client developer.
- **`tools/list` is about 7 KB** for seven tools: each carries an `inputSchema`, an `outputSchema` (because the tools return Pydantic models), annotations and a docstring-derived description. That's context you pay for on every Claude request that includes these tools. Rerun with `--full` and read the `query_database` entry.

## Step 2: The Same Server Through the Official SDK (stdio and HTTP)

```bash
python labs/lab02_sdk_client.py                    # stdio, mode="legacy" (initialize handshake)
python labs/lab02_sdk_client.py --transport http   # Streamable HTTP on 127.0.0.1:<free port>/mcp, mode="auto"
```

The script lists tools with their read-only annotation, reads the `db://schema` **resource**, renders the `triage_bug` **prompt** with input `{"issue_text": "ZeroDivisionError in pricing.py"}`, runs a parameterized query and searches the sample repo for `len(totals)`.

**Expected output (stdio):**

```text
connected: m09-ops-server 1.0.0 (protocol 2025-11-25)
  tool system_diagnostics   read-only args=[]
  tool disk_usage           read-only args=[]
  tool list_tables          read-only args=[]
  tool query_database       read-only args=['params', 'sql']
  tool list_repo_files      read-only args=['glob']
  tool read_repo_file       read-only args=['end_line', 'path', 'start_line']
  tool search_repo          read-only args=['glob', 'pattern', 'regex']
resource db://schema -> 3 CREATE TABLE statements
prompt triage_bug -> 1 message(s), role=user
query_database -> isError=False rows=[['hardware', 2], ['services', 1], ['software', 2]]
search_repo -> inventory/pricing.py:30  return round(sum(totals) / len(totals), 2)
```

**Expected output (`--transport http`)** is identical except for the first line:

```text
connected: m09-ops-server 1.0.0 (protocol 2026-07-28)
```

Same server, same tools, different protocol revision. Over HTTP the client ran in `mode="auto"`, probed `server/discover`, and the server supports the stateless `2026-07-28` revision, so no `initialize` handshake took place. Over stdio we forced `mode="legacy"`. Your client code didn't change at all, which is the point of a protocol SDK.

The search hit is the line the bug-triage swarm will fix in the capstone.

## Step 3: Claude Driving MCP Tools (Offline and Live)

```bash
python labs/lab03_claude_over_mcp.py            # scripted Claude (offline), real MCP server
python labs/lab03_claude_over_mcp.py --live     # real claude-opus-5-5; needs ANTHROPIC_API_KEY
```

The script starts the server with only a database (no `--repo-root`), so **only four tools are registered**. It converts `tools/list` into Claude tool definitions namespaced `ops__*`, then runs `ClaudeMCPToolLoop` on this question:

```text
Which region had the highest 2025 revenue, and what Python version is the ops server running?
```

Offline, the scripted model behaves the way Claude does on this prompt: turn 1 emits **two parallel `tool_use` blocks**; turn 2 reads the tool results and answers. Only the `tools/call` frames are printed, at 160 characters each.

**Expected output** (the `platform` string and the character count on the `id:3` result depend on your machine and Python version):

```text
Claude tool definitions bridged from MCP tools/list:
  ops__system_diagnostics    <- system_diagnostics
  ops__disk_usage            <- disk_usage
  ops__list_tables           <- list_tables
  ops__query_database        <- query_database
  example: name='ops__query_database' required=['sql'] properties=['params', 'sql']

USER: Which region had the highest 2025 revenue, and what Python version is the ops server running?
   -> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"system_diagnostics","arguments":{}}}
   <- {"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"{\n  \"platform\": \"Linux-6.18.44-fc-v139-x86_64-with-glibc2.39\",\n  \"python_version\": \"3.13.16\",\n ...(+427 chars)
   -> {"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"query_database","arguments":{"sql":"SELECT r.name, ROUND(SUM(o.quantity * p.unit_price * (1 - o....(+229 chars)
   <- {"jsonrpc":"2.0","id":4,"result":{"content":[{"text":"{\n  \"columns\": [\n    \"name\",\n    \"revenue\"\n  ],\n  \"rows\": [\n    [\n      \"North America\",\...(+475 chars)
tool_use -> ops__system_diagnostics (MCP system_diagnostics) is_error=False
tool_use -> ops__query_database (MCP query_database) is_error=False

CLAUDE (2 turns, stop_reason=end_turn): The server runs Python 3.13.16. North America leads 2025 revenue with $404,951.50; 4 regions reported sales.

Same tools via the Claude API MCP connector (remote HTTPS servers only):
{
  "betas": [
    "mcp-client-2025-11-20"
  ],
  "mcp_servers": [
    {
      "type": "url",
      "url": "https://mcp.example.com/mcp",
      "name": "ops"
    }
  ],
  "tools": [
    {
      "type": "mcp_toolset",
      "mcp_server_name": "ops",
      "default_config": {
        "enabled": false
      },
      "configs": {
        "query_database": {
          "enabled": true
        }
      }
    }
  ]
}
```

**Trace the IDs.** The Claude-facing name `ops__query_database` was mapped back to the MCP name `query_database` before the `tools/call` went on the wire. JSON-RPC ids 1 and 2 were `initialize` and `tools/list`, so the two tool calls are ids 3 and 4. Both `tool_result` blocks went back to Claude in **one** user message; `tests/test_mcp_bridge.py` asserts that.

The last block is the same integration done the other way: the **MCP connector** request. Here Anthropic's servers would be the MCP client, which only works for a server reachable over public HTTPS. Note the allow-list: `default_config.enabled=false` plus `configs.query_database.enabled=true` exposes exactly one tool.

**With `--live`:** expect different wording, possibly one tool call at a time, and possibly a `list_tables` call before querying. That's the model exploring. The numbers in the answer must match `$404,951.50` for North America; if they don't, the model guessed instead of using tools.

## Step 4: The Hierarchical Analytics Team

```bash
python labs/lab04_analytics_team.py            # scripted
python labs/lab04_analytics_team.py --live     # real claude-opus-5-5
```

Input request:

```text
Give the board a one-page view of how 2025 went: where revenue came from and how it trended.
```

**Expected output** (the `WARNING` line goes to stderr, so it appears first in a terminal):

```text
WARNING m09_multi_agent_mcp.team: task t2 attempt 1 failed: QueryExecutionError: no such column: o.quarter
== transcript (every hop is a typed Envelope)
req0001-001     supervisor -> data_engineer data_request
req0001-002  data_engineer -> supervisor    data_finding
req0001-003     supervisor -> data_engineer data_request
req0001-004  data_engineer -> supervisor    data_finding
req0001-005     supervisor -> data_engineer data_request
req0001-006  data_engineer -> supervisor    data_finding
req0001-007     supervisor -> report_writer report_request
req0001-008  report_writer -> supervisor    report_result

== findings
[t1] attempts=1 4 row(s) :: What was 2025 revenue by region?
[t2] attempts=2 4 row(s) :: What was 2025 revenue by quarter?
[t3] attempts=1 1 row(s) :: Which product earned the most revenue in 2025?

== executive summary
2025 revenue reached $1,006,200.50, led by North America (40% of total)
  - North America generated $404,951.50; LATAM trailed at $111,481.00.
  - Strongest quarter: Q3 ($320,518.50); weakest: Q1 ($205,420.50).
  - Top product: Edge Gateway with $487,020.00.
  ! Revenue concentration: North America alone is 40% of sales.
  > Fund a LATAM growth pilot and protect North America renewals.
```

**What to notice:**

- **Hierarchy in the transcript.** Every line has the supervisor on one side, and workers never address each other.
- **Self-correction is bounded and visible.** Task `t2`'s first SQL used a non-existent `o.quarter` column. The executor's error was fed back, and attempt 2 derived the quarter from `order_date`. There are only two attempts, so a third bad query would have produced a `DataFinding` with `error` set, not an exception.
- **The writer can't hallucinate numbers it was not given.** Every figure in the summary comes from the findings; offline, the scripted writer literally parses them from its prompt. Cross-check `$404,951.50` against Step 3: two different paths (a direct SQL tool call and the team) agree.

## Debugging Notes and Common Failures

| Symptom | Likely cause | Fix |
|---|---|---|
| `MCPClientError: server exited while waiting for initialize; stderr: [...ModuleNotFoundError...]` | the child can't import the package | use `launch.server_env()` (sets `PYTHONPATH`); MCP hosts do **not** forward your shell environment |
| `server wrote non-JSON to stdout` in the client log | a `print()` (or a library banner) in the server | log to **stderr** only; `logging.basicConfig(stream=sys.stderr)` |
| client hangs, then times out | server blocked writing to a full stderr pipe, or waiting for the `initialized` notification | drain stderr continuously; always send `notifications/initialized` |
| `ModuleNotFoundError: No module named 'mcp.server.fastmcp'` | v1 tutorial code on mcp 2.x | `from mcp.server.mcpserver import MCPServer` |
| `isError: true` with `Error executing tool X` and nothing else | an *unexpected* exception in the tool (the SDK masks it) | read the server's stderr traceback; raise `ToolError` for anticipated failures |
| HTTP client gets a 4xx before any JSON-RPC happens | DNS-rebinding protection rejected the Host/Origin header | connect via `127.0.0.1`/`localhost`, or configure `TransportSecuritySettings(allowed_hosts=...)` deliberately |
| `400` from the API mentioning `temperature` or `tool_choice` | sampling params or a forced tool choice on `claude-opus-5-5` | remove sampling params; use `tool_choice={"type":"auto"}` and steer in the prompt |
| Claude calls `ops__query_database`, the server says `Unknown tool` | the namespaced name was sent on the wire | map back through `BridgedTool.mcp_name` |
| `Address already in use` with `--transport http` | port 8765 is taken | pass a free `--port` (lab 2 picks one automatically) |

To inspect a full frame, rerun lab 1 with `--full`, or set `on_frame=lambda f: print(f.render(None))`. To see the server's own logs, add `--log-level DEBUG` to the server command (`server_command(extra=["--log-level", "DEBUG"])`) and print `client.stderr_tail` after the session.

## Stretch Exercises

1. **Pagination.** Make `tools/list` paginate (two tools per page) by registering a custom handler, and confirm `RawStdioMCPClient.list_tools()` follows `nextCursor`.
2. **Cancellation.** Add a slow tool (`time.sleep(5)`), call it with `request(..., timeout_s=1)`, and find the `notifications/cancelled` frame in `client.frames`.
3. **Resource-first prompting.** Change the data engineer to receive `db://schema` via `resources/read` instead of `executor.schema_ddl()`, so the schema really comes from the MCP server.
4. **Consensus panel.** Run the data engineer three times per question (three scripted drafts), execute all three queries, and accept a finding only when at least two result sets are equal. Where does this sit in the topology diagram from Lesson 1?
5. **Live comparison.** Run Step 3 with `--live` at `effort="low"` and `"high"` (edit `ClaudeMCPToolLoop(effort=...)`) and compare the number of tool calls and turns.
