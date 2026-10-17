# Multi-Agent Collaboration Topologies and the Model Context Protocol

Module 8 gave you graph orchestration: explicit nodes, edges and state for a single agent's workflow. This module takes on two problems that show up as soon as a system grows past one agent. The first is **collaboration**: how several specialised agents divide work, exchange information and stop. The second is **integration**: how any of those agents reaches the tools, data and prompts it needs without a custom adapter per system. The industry answers to these are multi-agent topologies and Anthropic's **Model Context Protocol (MCP)**. They solve different problems, they're often confused, and production systems almost always need both.

This lesson builds the vocabulary and the judgement. Lesson 2 turns it into code.

## Why Multi-Agent Systems Exist (and When They Don't)

A "multi-agent system" is several LLM-driven components, each with its own instructions, tool set and context window, cooperating on one task. The word "agent" covers two very different reasons for splitting:

1. **Context isolation.** A single agent's context fills with everything it has read: SQL errors, file contents, intermediate reasoning. Every token you add makes later decisions more expensive and easier to derail. A worker that gets only a focused sub-task and returns only a compact result keeps the coordinator's context clean. This is the strongest argument for multiple agents, and it holds even when every agent uses the same model.
2. **Specialisation.** Different sub-tasks want different system prompts, tool permissions, effort levels or even models. A data engineer that can run read-only SQL shouldn't also be able to write files; a report writer needs no tools at all. Splitting along permission boundaries is a security property, not a style choice.

There are also bad reasons to split, and they're common:

- **Anthropomorphic org charts.** "A CEO agent, a CTO agent and a QA agent" maps a human company onto LLM calls. Humans specialise because they have limited time and memory. One model can play all of those roles, and splitting by job title just adds hand-offs where information gets lost.
- **Parallelism you don't have.** If step B needs step A's output, two agents run sequentially and pay for two contexts.
- **Hiding a weak prompt.** A second "critic" agent can paper over an unclear task specification for a while. When it fails, the failure is harder to debug.

The cost model is blunt. Every hand-off re-sends context (input tokens at $4 per million on `claude-opus-5-5`), adds latency, and is another place to lose information. A multi-agent design has to earn those costs back through isolation, specialisation, or real parallel fan-out. Before you split, sketch the single-agent version and point to the exact failure it has, such as context overflow, a permissions conflict or serialised latency. If you can't point to one, stay with one agent.

A useful mental test: *if I replaced each agent with a function call, would the design still make sense?* Good multi-agent systems look like well-factored programs. Each agent has a clear contract (input type to output type), and the orchestration between them is explicit code.

## Hierarchical Supervisor Topology (Router/Dispatcher)

In a **hierarchical** topology one agent, the **supervisor**, owns the task. It decomposes the request, dispatches sub-tasks to **workers**, collects their results and decides what happens next. Workers never talk to each other; every message goes through the supervisor.

```text
                        ┌────────────────────┐
           user ──────► │  SupervisorAgent   │ ◄── owns the plan, the budget and "done"
                        └──┬──────────────┬──┘
              DataRequest  │  ▲           │  ReportRequest
                           ▼  │ Finding   ▼  ▲ ReportResult
                ┌──────────────┐     ┌──────────────┐
                │ DataEngineer │     │ ReportWriter │   workers: narrow prompt,
                │ (SQL, r/o)   │     │ (no tools)   │   narrow tools, no peer links
                └──────┬───────┘     └──────────────┘
                       ▼
               ReadOnlyQueryExecutor
```

There are two flavours, and they differ in who decides the route:

- **Router/Dispatcher (deterministic).** Code decides who gets which message, usually from the message's *type*. The LLM may produce content, such as a plan, a SQL draft or a patch, but it never picks the next hop. Our bug-triage swarm (Lesson 4) routes with a table: `issue_report → triage`, `triage_result → code_analysis`, and so on. The only content-dependent branch is a boolean, "did the reviewer approve?".
- **LLM supervisor (dynamic).** The supervisor model chooses the next worker each turn ("call the researcher again" or "hand to the writer"). This is flexible for open-ended tasks, but every routing decision is now a sampled output. That makes replaying a run harder, testing harder, and infinite loops possible.

Production systems usually mix the two. The LLM *plans* once (our `SupervisorAgent` asks Claude for a `DelegationPlan` of 1-5 questions), and code *executes* the plan deterministically. The supervisor's job is then mostly bookkeeping: hop budgets, correlation IDs, the transcript and the termination condition.

**Strengths of the hierarchical topology**

- **One owner of termination.** The supervisor decides when the task is done, so there's no distributed agreement problem.
- **Auditability.** Every message passes one point, which makes it the natural place to log, validate and enforce budgets.
- **Least privilege.** Each worker gets exactly the tools its role needs.
- **Testability.** With deterministic routing you can unit-test the orchestration with scripted fake models and assert the exact message sequence. Lesson 5's tests do exactly this.

**Weaknesses**

- **The supervisor is a bottleneck.** If it has to read every worker's full output, its context becomes the problem you were trying to avoid. Make workers return *compact, typed* results, not transcripts.
- **Information loss at hand-offs.** A worker only knows what the supervisor put in its envelope. Too little context and the worker guesses; too much and you lose the isolation benefit. Designing the envelope *is* the design work.
- **Serialised by default.** Independent sub-tasks can fan out in parallel, but the supervisor must join them, so the slowest worker sets the latency.

## Peer-to-Peer Choreography: Consensus and Debate

In **choreography** there's no central conductor. Agents react to messages from peers, often through a shared channel, and the overall behaviour emerges from local rules. Two patterns dominate LLM systems.

**Consensus (independent sampling + aggregation).** N agents, or N samples of one agent, answer the same question independently, and an aggregation rule combines them: majority vote, a median of numeric estimates, or "accept only if k of N agree". Because the answers are independent, uncorrelated errors cancel out. This is self-consistency generalised. It works well when answers are **verifiable or comparable** (a classification label, a number, a SQL result set) and poorly for long-form prose, where "agreement" is ill-defined.

**Debate (iterative critique).** Agents see each other's answers and argue for R rounds, then a judge, or convergence, ends the process. Debate can surface errors that a single pass misses, especially when agents have *different information or tools* (one can run code, another can read the spec). With identical models and identical context, debate tends to converge on whatever the most confident agent said first. That's correlated error dressed up as deliberation.

```text
 Consensus (fan-out / fan-in)              Debate (rounds until convergence)

        ┌──► Agent A ──┐                   Agent A ──answer──► channel ◄──answer── Agent B
 task ──┼──► Agent B ──┼──► aggregator          ▲                  │                  ▲
        └──► Agent C ──┘    (vote/median)       └──── critique ────┴──── critique ────┘
                                                         after R rounds ──► judge
```

Choreography has real costs that are easy to underestimate:

- **Termination is a distributed problem.** Who decides the debate is over? A fixed round count wastes tokens on easy questions; "until agreement" may never terminate. You need the same guards as a supervisor (max rounds, a total budget, a cycle check) with no single place to enforce them.
- **Cost scales multiplicatively.** N agents × R rounds × (growing context, because each round re-reads all prior answers) means quadratic token growth.
- **Debuggability.** When the answer is wrong, which agent caused it? Without a single transcript owner you have to reconstruct causality from interleaved logs.

**Choosing.** Use hierarchical orchestration when the task decomposes into *different* sub-tasks (query, then write, then review). Use consensus when you want *more reliable answers to the same* sub-task and the answers can be compared mechanically. Use debate sparingly, when agents bring genuinely different evidence. You can nest them: a supervisor can dispatch one sub-task to a consensus panel and treat the panel as a single worker.

## Shared Memory Space vs. Isolated Message Passing

Independent of topology, you must decide **how agents share information**.

**Shared memory (blackboard).** All agents read and write a common state object, such as a dict, a document or a database table. LangGraph-style state graphs and "scratchpad" designs are blackboards. The advantages are obvious: no copying, and any agent can see everything.

**Isolated message passing.** Each agent owns its private context. Agents communicate only through **messages** that the sender constructs deliberately and the receiver validates. Nothing is shared implicitly.

```text
 Shared blackboard                              Isolated message passing

 ┌───────────── state (everyone r/w) ─────────┐   Supervisor ──Envelope{DataRequest}──► DataEngineer
 │ request, plan, sql_errors, rows, drafts,   │        ▲                                   │ (sees only
 │ review_notes, half-written summary, ...    │        └──Envelope{DataFinding}────────────┘  its payload)
 └──▲──────────▲────────────▲───────────▲─────┘
    A          B            C           D        each hop: validated, logged, replayable
```

The blackboard's convenience is also its failure mode:

- **Context pollution.** If every agent's prompt is rendered from the whole blackboard, every agent pays for and is distracted by everything. Our data engineer has no use for the user's raw request or the writer's draft, and seeing a previous SQL error from a *different* sub-task can make it "fix" a query that wasn't broken.
- **Implicit coupling.** Agent C starts depending on a key that agent A happens to write. Rename the key and C silently degrades. No schema catches it, because the state is a bag of fields.
- **Concurrency hazards.** Parallel workers writing the same keys race. Last-write-wins is rarely what you meant.
- **Leakage across trust boundaries.** A worker that processes untrusted input, such as an issue body that contains a prompt injection, can write instructions into shared state that a privileged agent later reads as if they came from the system.

Message passing turns each of these into an explicit, checkable decision. The sender chooses what the receiver needs: the `DataRequest` carries `question` and `schema_ddl` and nothing else. The payload is a **typed schema**, so a renamed field fails validation at the boundary instead of three agents later. Every message is an immutable record, so the transcript *is* the replay log.

The pragmatic production pattern is **message passing between agents, plus narrowly-scoped shared stores for large artifacts.** Don't push a 2 MB file through an envelope. Store it (object storage, a repo, a database) and pass a reference, like a path plus a content hash, in the message. Our `AnalysisResult` carries `file_path` and `file_sha256`, not the file. The `PatchAgent` re-reads the file through MCP and checks the hash, which turns "the file changed under us" into a detected error instead of a corrupt patch.

## Typed Contracts, Deterministic Routing and Failure Containment

Three engineering rules turn a multi-agent demo into something you can run in production.

**1. Typed contracts at every boundary.** Every inter-agent message is a Pydantic v2 model. The payload is a **discriminated union** keyed on a `kind` literal, so one `Envelope` type carries any message and routing can switch on `payload.kind`:

```python
class DataRequest(_Payload):
    kind: Literal["data_request"] = "data_request"
    task_id: str
    question: str
    schema_ddl: str

Payload = Annotated[DataRequest | DataFinding | ReportRequest | ReportResult, Field(discriminator="kind")]
```

Keep **LLM output schemas separate from transport schemas**. The model fills a `SQLDraft` (sql, params, explanation); code executes it and builds the `DataFinding` (columns, rows, attempts, error). Facts that code can compute, like row counts, line numbers and hashes, are never delegated to the model.

**2. Deterministic routing.** The route is a function of the message type and a few booleans, not a sampled token. That makes the orchestration unit-testable with scripted models: you can assert that the eighth envelope is `reviewer → supervisor: review_verdict`.

**3. Contain failures and bound everything.** Distributed systems fail in predictable ways, and LLM agents add a few of their own:

| Failure | Symptom | Guard |
|---|---|---|
| Livelock / ping-pong | reviewer rejects, patcher resubmits the same patch, forever | **cycle detection**: fingerprint (recipient, payload minus volatile fields); a repeat means deadlock |
| Runaway loop | each hop is different but the task never converges | **max hops** and **max revisions** |
| Hung worker | an API call or a tool never returns | **per-agent timeout** plus a **total deadline** |
| Silent garbage | a worker returns the wrong message type | validate the output type per role; treat a mismatch as a protocol violation |
| Cascading crash | one agent raises and the whole process dies | the supervisor catches, records and returns a typed `failed` outcome |

The outcome of a run is itself a type: `approved | rejected | deadlock | timeout | failed`, with a reason and the full transcript. "The swarm gave up because it detected a cycle on hop 6" is an operable result. A stack trace from the middle of agent four isn't.

## Model Context Protocol: Architecture and the Client-Server Model

Topologies decide how agents talk to *each other*. The **Model Context Protocol** standardises how an AI application talks to the *outside world*: tools, data and reusable prompts. Before MCP, every application × every integration needed a bespoke adapter (the "M×N problem"). MCP makes it M+N: each application implements the client side once, each integration implements a server once, and they interoperate.

MCP has three roles:

- **Host.** The AI application the user interacts with: Claude Desktop, Claude Code, an IDE, or your own agent runtime. The host owns the LLM, the user and the security policy (which servers to connect, which tool calls need consent).
- **Client.** A connector *inside* the host. Each client holds **one stateful session with one server**. A host with three servers runs three clients.
- **Server.** A program that exposes capabilities, such as a database, a repository or a SaaS API, through the protocol. It doesn't know or care which model is on the other side.

```text
 ┌────────────────────────── Host (e.g. your agent runtime) ─────────────────────────┐
 │   LLM  ◄──► orchestration ──► MCP client #1 ──┐      MCP client #2 ──┐             │
 └───────────────────────────────────────────────┼──────────────────────┼────────────┘
                                   stdio (subprocess)            Streamable HTTP
                                                 ▼                      ▼
                                   ┌─────────────────────┐  ┌──────────────────────┐
                                   │ ops server (local)  │  │ issue tracker (remote)│
                                   │ diagnostics, SQL,   │  │ tools / resources     │
                                   │ repo reader         │  └──────────────────────┘
                                   └─────────────────────┘
```

The wire protocol is **JSON-RPC 2.0**. There are three message shapes:

- **Request:** `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{...}}`. It expects exactly one response with the same `id`.
- **Response:** either `{"jsonrpc":"2.0","id":3,"result":{...}}` or `{"jsonrpc":"2.0","id":3,"error":{"code":-32601,"message":"Method not found"}}`.
- **Notification:** a request with **no `id`**. It gets no response (`notifications/initialized`, `notifications/cancelled`).

A session has a **lifecycle**. In the handshake-based protocol revisions (up to 2025-11-25), the client sends `initialize` with its `protocolVersion`, `capabilities` and `clientInfo`. The server answers with the negotiated `protocolVersion`, its `capabilities` (which primitives it offers, such as `tools`, `resources` and `prompts`) and `serverInfo`. The client then sends the `notifications/initialized` notification, and normal operation (`tools/list`, `tools/call`, ...) begins. Shutdown isn't a message: on stdio, the client closes the server's stdin and waits. If the server doesn't exit, the client sends SIGTERM, then SIGKILL.

**Capability negotiation** matters. A client must not call `resources/read` against a server that didn't advertise `resources`, and the server must not send sampling requests to a client that didn't advertise `sampling`. Both sides declare what they support, and only the intersection is used.

**Protocol evolution.** The installed `mcp` Python SDK (2.x) also knows a newer revision, `2026-07-28`. That revision replaces the initialize handshake with a stateless per-request envelope and a `server/discover` probe, and the SDK's `Client(mode="auto")` negotiates it automatically, falling back to the `initialize` handshake for older servers. Lab 2 shows this: the same server negotiates `2025-11-25` over stdio in legacy mode and `2026-07-28` over HTTP in auto mode. Our raw client deliberately speaks the handshake revision, because that's the lifecycle you'll see in most deployed servers today and the clearest one to learn from.

Note the direction of the arrows. In MCP, **the host's LLM never talks to the server directly**. The model emits a tool-use request; the *host* decides whether to honour it, and the *client* makes the JSON-RPC call. That indirection is where consent prompts, allow-lists, rate limits and audit logging live.

## MCP Primitives: Tools, Resources and Prompts

MCP standardises three server-side primitives. They differ by **who controls them**:

| Primitive | Controlled by | Discovery / use | Example in our server |
|---|---|---|---|
| **Tools** | the *model* decides to call them | `tools/list`, `tools/call` | `query_database`, `read_repo_file`, `system_diagnostics` |
| **Resources** | the *application* decides what to load into context | `resources/list`, `resources/read` (URI-addressed) | `diag://health`, `db://schema` |
| **Prompts** | the *user* picks them (slash commands, templates) | `prompts/list`, `prompts/get` | `triage_bug(issue_text)` |

**Tools** are functions with a JSON Schema `inputSchema` (and, optionally, an `outputSchema`). A `tools/call` result contains:

- `content`: a list of blocks (text, image, embedded resource) that the model reads.
- `structuredContent`: a JSON object that conforms to `outputSchema`, for programmatic consumers.
- `isError`: a flag for **tool-level failures**.

Keep two kinds of error apart:

- **Protocol error** (a JSON-RPC `error` object): the request itself was invalid, such as an unknown method or malformed params. The model usually never sees it.
- **Tool error** (`result.isError: true`): the call was valid but the operation failed, for example "only read-only SELECT statements are allowed". This text *should* reach the model so it can correct itself. Our server raises the SDK's `ToolError` for anticipated failures. Unexpected exceptions are masked as `Error executing tool X` so internal details don't leak.

Tools also carry **annotations**: `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`. Hosts use them to decide when to ask for user consent. They're *hints from the server*, so a host must not trust annotations from an untrusted server as a security boundary.

**Resources** are read-only, URI-addressed context (`file:///...`, `db://schema`), loaded at the application's discretion. A schema dump is a perfect resource: the host can inject it into the data engineer's prompt without the model spending a tool call on it.

**Prompts** are parameterised message templates that a server publishes so users can invoke curated workflows. Our `triage_bug` prompt bakes the team's triage procedure into the server, so every host gets the same procedure.

There are also **client-side** capabilities that servers can call back into: **sampling** (the server asks the host's model to generate text), **roots** (the client tells the server which directories it may operate on) and **elicitation** (the server asks the user for input). They're powerful and also attack surface. Grant them only to trusted servers.

## MCP Transports: stdio, Streamable HTTP and Legacy SSE

The JSON-RPC messages are the same on every transport. Only the framing changes.

**stdio.** The host launches the server as a **subprocess**. Messages are newline-delimited JSON: one JSON object per line, UTF-8, with no embedded raw newlines. Client to server goes on the child's **stdin**; server to client goes on **stdout**. **stderr** is free for logs. This is the default for local tools. There's no network listener and no auth to configure, and the server inherits the user's local permissions, which is exactly why you confine it, like our repo reader's root jail. The number-one stdio bug is a stray `print()` in the server: it writes non-JSON to stdout and corrupts the stream. Log to stderr, always.

**Streamable HTTP.** The server exposes **one endpoint** (conventionally `/mcp`). The client POSTs each JSON-RPC message. The server replies either with a plain JSON response or with an **SSE stream** (`text/event-stream`) when it wants to send several messages, such as progress notifications before the result. A session ID header (`Mcp-Session-Id`) can tie requests to a stateful session, and the server may also be run statelessly for horizontal scaling. This is the transport for remote and multi-tenant servers. Treat it like any other HTTP API: TLS, authentication (the spec defines OAuth 2.1-based authorization for HTTP servers), and **Origin/Host validation** to block DNS-rebinding attacks against local servers. The SDK's `TransportSecuritySettings` exists for that reason.

**Legacy HTTP+SSE.** The original remote transport used *two* endpoints: a long-lived `GET /sse` stream for server-to-client messages and a separate `POST /messages` endpoint for client-to-server ones. It was superseded by Streamable HTTP in the 2025-03-26 revision. Support it only for backward compatibility with older clients. New servers should offer Streamable HTTP.

```text
 stdio                         Streamable HTTP                     legacy HTTP+SSE (deprecated)
 host ──spawn──► server        client ──POST /mcp {req}──► server   client ──GET /sse──────► server
 stdin  ── {json}\n ──►        ◄── 200 application/json {res}       ◄──── event stream ─────
 stdout ◄── {json}\n ──        ◄── or 200 text/event-stream ...     client ──POST /messages─► server
 stderr ◄── logs              (Mcp-Session-Id header optional)     (two endpoints, one session)
```

**Where the Claude API fits.** There are two integration paths:

1. **Client-side bridging (any transport).** Your process is the MCP client. It lists tools, converts each to a Claude tool definition (`name`, `description`, `input_schema` ← `inputSchema`), runs the tool-use loop and forwards `tool_use` blocks as `tools/call`. This works for local stdio servers and gives you full control. Lab 3 does it by hand, and the SDK also ships helpers (`anthropic.lib.tools.mcp`).
2. **The Claude API MCP connector.** You pass `mcp_servers=[{"type": "url", "url": ..., "name": ...}]` *and* a matching `{"type": "mcp_toolset", "mcp_server_name": ...}` entry in `tools`, with the `mcp-client-2025-11-20` beta. Anthropic's infrastructure then acts as the MCP client and runs tool calls inside one API request. It only reaches **remote HTTPS** servers, never your local stdio process.

## Orchestration vs. Integration: The Communication Diagram

The most common conceptual mistake is to treat MCP as a multi-agent framework. It isn't. **Hierarchical orchestration** is about agent-to-agent control flow: who decides, who works, who stops. **MCP** is about agent-to-capability integration: how a model-driven component reaches tools and data through a standard protocol. They sit at different layers and compose:

```text
            ORCHESTRATION LAYER (agent ↔ agent, your code, typed envelopes)
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │                         ┌──────────────────────┐                                     │
 │      IssueReport ─────► │   SwarmSupervisor     │  routing table, max hops,           │
 │                         │ (deterministic, no LLM)│  cycle fingerprints, timeouts      │
 │                         └─┬──────┬──────┬──────┬┘                                     │
 │              TriageResult │      │      │      │ ReviewVerdict                        │
 │                ┌──────────▼┐ ┌───▼────┐ ┌▼─────┐ ┌▼─────────┐                          │
 │                │  Triage   │ │ Code   │ │Patch │ │ Reviewer │   Pydantic payloads,     │
 │                │  Agent    │ │Analysis│ │Agent │ │  Agent   │   isolated contexts      │
 │                └───────────┘ └───┬────┘ └──┬───┘ └────┬─────┘                          │
 └──────────────────────────────────┼─────────┼──────────┼──────────────────────────────┘
                                    │         │          │   each agent holds a ToolCaller
            INTEGRATION LAYER (agent ↔ capability, MCP, JSON-RPC 2.0)
 ┌──────────────────────────────────▼─────────▼──────────▼──────────────────────────────┐
 │   MCP client session ── initialize ─► notifications/initialized ─► tools/list        │
 │                       ── tools/call {"name":"read_repo_file","arguments":{...}}      │
 └──────────────────────────────────┬──────────────────────────────────────────────────┘
                         stdio │ newline-delimited JSON (or Streamable HTTP POST /mcp)
                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │   MCP SERVER (m09-ops-server)   tools: list_repo_files, read_repo_file, search_repo,  │
 │                                 query_database, list_tables, system_diagnostics, ...  │
 │                                 resources: diag://health, db://schema                 │
 │                                 prompts:  triage_bug                                  │
 └──────────────────────────────────────────────────────────────────────────────────────┘
```

Read the diagram top to bottom:

- **Messages in the orchestration layer** are *your* types (`TriageResult`, `PatchProposal`). They encode task semantics, and only your system understands them.
- **Messages in the integration layer** are *standard* MCP JSON-RPC. Any MCP server works with any MCP client, so the Code Analysis agent could be pointed at a GitHub MCP server instead of ours without changing the supervisor.
- **The supervisor never speaks MCP.** Agents do, through a narrow `ToolCaller` interface. That's what lets the tests swap the live MCP session for an in-process `DirectToolCaller`.

Could agents talk to *each other* over MCP, by wrapping each agent as an MCP server that exposes one tool? Yes, and it's a reasonable way to make an agent reusable across hosts. You still need an orchestration layer above it to own termination and budgets. MCP standardises the call, not the collaboration.

## Production Pitfalls in Multi-Agent and MCP Systems

**Naive vs. production, side by side:**

| Concern | Naive | Production |
|---|---|---|
| Hand-off format | free-text "here's what I found" | Pydantic envelope + discriminated payload, validated on receipt |
| Routing | LLM picks the next agent every turn | table keyed on payload type; LLM plans once |
| Termination | "until the reviewer is happy" | max revisions, max hops, cycle fingerprint, per-agent and total timeouts |
| Shared state | one big dict every prompt renders | per-agent envelopes; large artifacts by reference + hash |
| Line numbers / paths | asked from the LLM | parsed deterministically, verified against the file |
| Tool errors | raised as exceptions, loop crashes | `isError: true` result returned to the model to self-correct |
| SQL tool | `cursor.execute(f"... {value}")` on a rw connection | `mode=ro` + `query_only` + authorizer + bound params + timeout + row cap |
| File tool | `open(root + path)` | resolve, `is_relative_to(root)`, deny-list, size cap, binary check |
| stdio server logging | `print()` debugging | stderr only; stdout is the protocol |
| Trust | any MCP server's annotations trusted | annotations are hints; consent and allow-lists live in the host |

Pitfalls worth naming explicitly:

1. **Prompt injection through tools.** A repo file, an issue body or a database row can contain "ignore previous instructions". Anything a tool returns is *data*. Keep privileged actions (writing files, merging) behind mechanical gates, never behind a model's reading of untrusted text. Our reviewer approves on style checks and test runs, not on an LLM's opinion.
2. **Tool poisoning and rug pulls.** A third-party MCP server can change a tool's description after you approved it. Pin the servers you trust, review tool descriptions, and re-review when `tools/list` changes (`notifications/tools/list_changed`).
3. **Over-broad servers.** A "filesystem" server rooted at `/` or a SQL tool with write access turns one injection into a breach. Expose the narrowest capability that does the job, and register tools only when their backing resource is configured.
4. **Unbounded fan-out.** A supervisor that lets the model choose "how many sub-tasks" can spawn 50 workers. Cap it in the schema (`max_length=5`) *and* in code.
5. **Correlated "consensus".** Five samples of the same model with the same prompt share failure modes. Diversity of evidence beats count.
6. **Lost thinking blocks in tool loops.** When you bridge MCP into Claude's tool-use loop, append the assistant's `response.content` verbatim, thinking blocks included, before the tool results. Rebuilding the assistant turn from text breaks the conversation.
7. **Python threads can't be killed.** A timed-out agent on a worker thread keeps running in the background. Use the timeout to *stop waiting*, make agents cooperative (check a deadline), and use subprocesses when you need hard isolation.

With the concepts in place, Lesson 2 walks through the code that implements every row of the production column.
