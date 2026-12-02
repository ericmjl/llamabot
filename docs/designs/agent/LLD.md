# `llamabot.agent` — Low-Level Design

**Created**: 2026-12-02

**Last updated**: 2026-12-02 — Phase 1: async loop, typed events, parallel tools, retries, usage, Anthropic cache breakpoints, cancellation.

**HLD Link**: [../../high-level-design.md](../../high-level-design.md)

## Requirements (EARS)

- [loop-EARS.md](./loop-EARS.md) — turn loop, LiteLLM messages, parallel tools, errors, retries, usage, streaming, cancellation.

## Overview

`llamabot.agent` is the **daily-driver coding-agent loop** (comparable to [pi](https://github.com/earendil-works/pi)). Phase 1 is the core: an async loop over a **real LiteLLM chat-message list**, `tool_choice="auto"`, parallel tool execution, typed events, retries, usage/cost, Anthropic prompt-cache breakpoints, and clean cancellation.

It is **not** `AgentBot`. `AgentBot` (`llamabot.bot.agentbot`) stays the PocketFlow **notebook** reference graph with string `memory` and a terminal `respond_to_user` tool. This package does not import or wrap `AgentBot`.

## Phased delivery

| Phase | Scope | This PR |
| ----- | ----- | ------- |
| **1** | Loop, events, `@tool` schemas, retries, usage, cache breakpoints, cancel | Yes |
| **2** | Coding tools (`read` / `write` / `edit` / `bash`) as additional `@tool` callables passed into `Agent` | No — plug in via `tools=` |
| **3** | JSONL session persistence and compaction | No — persist `Agent.messages`; compaction via `transform_messages` |
| **4** | Typer CLI `llamabot agent run` / `llamabot agent acp` for T3 Code | No — consume `Agent.run()` event stream |

## Why a real message list

`AgentBot` stores `shared["memory"]` as strings (`"Chosen Tool: …"`, tool stdout). That cannot round-trip to LiteLLM, cannot represent `assistant.tool_calls` plus `role: tool` results, and cannot be compacted or replayed as a session.

Phase 1 stores OpenAI/LiteLLM dicts:

- `system` / `user` / `assistant` / `tool`
- assistant rows may include `tool_calls`
- tool rows include `tool_call_id` and `content`

Later JSONL sessions (phase 3) serialize this list as-is.

## Loop

One **turn** is: optional user append → repeat LLM step until a stopping condition.

```text
TurnStart
  while steps < max_steps:
    [transform_messages] → [cache_control if Anthropic] → acompletion(tool_choice="auto")
    stream AssistantTextDelta*
    append assistant message
    Usage (this step + cumulative)
    if no tool_calls: break
    run all tool_calls concurrently
    append tool results in assistant source order (ToolCallStart*, ToolResult*)
  TurnEnd
```

Stopping conditions:

- Assistant message with **no** `tool_calls` (plain text ends the turn; no `respond` tool).
- `max_steps` LLM calls reached (emit `Error`, then `TurnEnd` with reason `max_steps`).
- Cancellation (`cancel_event` or `asyncio.CancelledError`) after history is made consistent.
- Exhausted retries on a non-recoverable or still-failing LLM call (`Error`, `TurnEnd` reason `error`).

## Events

Dataclasses in `llamabot.agent.events`, streamed from `Agent.run` as an async iterator:

| Event | When |
| ----- | ---- |
| `TurnStart` | Beginning of `run` |
| `AssistantTextDelta` | Each streamed text delta (streaming only) |
| `AssistantMessage` | Assistant message assembled (content + tool_calls) |
| `ToolCallStart` | Before executing a tool call |
| `ToolResult` | After a tool returns or an error result is synthesized |
| `Usage` | After each successful LLM response (`response.usage` + `litellm.completion_cost`) |
| `Error` | Tool-loop abort (max steps, LLM failure after retries); tool failures are **tool results**, not this event |
| `TurnEnd` | Always last: `reason` is `completed`, `max_steps`, `cancelled`, or `error` |

Phase 4 (ACP / TUI) maps these events to the wire protocol. Phase 3 can log them next to JSONL messages.

## Tools

Reuse `llamabot.components.tools.tool` and its `json_schema`. The loop:

1. Builds LiteLLM `tools=` from each callable’s `json_schema`.
2. Invokes the underlying function (`FuncNode.func` when PocketFlow-wrapped, else the callable).
3. Runs **sync** tools in `asyncio.to_thread` so a batch can overlap; awaits native coroutines.

There is **no** default `respond_to_user` / `DEFAULT_TOOLS` injection. Callers pass the tool list they want (phase 2 coding tools included).

### Errors back to the model

These become `role: tool` messages with `is_error=True` on the `ToolResult` event; the loop **continues**:

- Unknown tool name
- Arguments that are not valid JSON objects
- Exceptions raised by the tool

## Parallelism and order

All tool calls from **one** assistant message run concurrently (`asyncio.gather`). Results are **appended in assistant source order**, not completion order, so LiteLLM sees `tool_calls[i]` paired with the i-th tool message.

## Retries

Transient LLM failures retry with exponential backoff (rate limit, timeout, connection, HTTP 408/429/5xx). Non-transient errors fail the turn after emitting `Error`. Tool errors are never retried by the loop (the model may retry by calling again).

## Usage and cost

Each LLM response contributes `prompt_tokens`, `completion_tokens`, `total_tokens` from `response.usage`, and a cost from `litellm.completion_cost`. `Usage` events include per-step and cumulative totals for the turn. Missing usage or a cost lookup failure counts as zeros rather than failing the turn.

## Anthropic cache breakpoints

When `model` looks like Anthropic (`anthropic/` prefix or `claude` in the name), the **outgoing** request (not the stored history) gets `cache_control: {type: ephemeral}` on:

1. The first `system` message
2. The latest message

That matches LiteLLM prompt-caching: stable prefix + growing tail. Stored `Agent.messages` stay plain strings/objects so JSONL sessions do not bake in cache hints.

## Cancellation and history

`Agent.run(..., cancel_event=)` races the LLM call against the event. `task.cancel()` raises `CancelledError` inside the loop.

Consistency rules:

- Cancel during streaming **before** the assistant row is committed: do not append a partial assistant message.
- Cancel after an assistant row with `tool_calls` is committed: every `tool_call_id` gets a tool message (completed results or a `cancelled` error) before `TurnEnd`.
- `TurnEnd.reason == "cancelled"`. `CancelledError` is re-raised after cleanup so asyncio task semantics stay correct.

## Observability

A recorder `Span` wraps the turn (`agent_turn`). LLM calls reuse the same span style as `make_async_response`. `@tool(span=True)` already spans tool bodies. The loop logs retries with loguru.

## Public API

```python
from llamabot.agent import Agent
from llamabot.components.tools import tool

@tool
def echo(text: str) -> str:
    """Return text.

    :param text: Value to echo.
    :return: The same text.
    """
    return text

agent = Agent(
    model="gpt-5.2",
    tools=[echo],
    system_prompt="You are a coding agent.",
    max_steps=20,
)
async for event in agent.run("hello"):
    ...
# agent.messages is the LiteLLM transcript
```

| Name | Role |
| ---- | ---- |
| `Agent` | Parameterized loop: model, tools, messages, max_steps, max_retries, stream, completion kwargs |
| `Agent.messages` | Live `list[dict]` transcript |
| `Agent.run` | Async iterator of events; optional `user_message` append; optional `cancel_event` |
| `transform_messages` | Optional hook applied before each LLM call (phase 3 compaction) |

Helpers used by the loop (all public, no underscore prefixes): `tool_function_name`, `tool_json_schema`, `tool_function`, `llm_tool_schemas`, `is_anthropic_model`, `with_cache_control`, `is_transient_llm_error`, `usage_from_response`, `cost_from_response`.

## How phases 2–4 attach

- **Phase 2 tools** — New `@tool` functions (read/write/edit/bash) go in e.g. `llamabot.agent.coding`; callers pass them as `tools=[...]`. The loop does not change.
- **Phase 3 sessions** — Write `Agent.messages` (and optionally events) as JSONL. On resume, construct `Agent(..., messages=loaded)`. Compaction replaces or wraps `transform_messages` to prune/summarize before `acompletion` without mutating the on-disk log until the session writer says so.
- **Phase 4 CLI** — A Typer app `llamabot agent` iterates `Agent.run`, prints events (`run`) or speaks ACP (`acp`). No argparse.

## Error handling

| Condition | Behavior |
| --------- | -------- |
| Tool exception / bad JSON / unknown name | Tool-result error string; continue |
| Transient LLM error | Retry with backoff up to `max_retries` |
| LLM error after retries | `Error` + `TurnEnd(reason="error")`; assistant row not appended for that failed call |
| `max_steps` | Finish in-flight tools if any, then `Error` + `TurnEnd(reason="max_steps")` |
| Cancel | Consistent history; `TurnEnd(reason="cancelled")`; re-raise `CancelledError` when that was the trigger |

## Edge cases

1. Empty `tools` — `tool_choice="auto"` with no tool schemas; model can only text-complete.
2. Tool call with missing `id` — synthesize a stable id so the tool message can pair.
3. `completion_cost` raises — cost `0.0` for that step.
4. Streaming provider returns a full `ModelResponse` — treat as non-streamed assembly; skip deltas if none were observed.

## Dependencies

- LiteLLM via `configured_litellm()` (`acompletion`, `completion_cost`, `stream_chunk_builder`)
- `@tool` / `json_schema` from `llamabot.components.tools`
- `extract_tool_calls` / `extract_content` from `llamabot.bot.simplebot`
- Recorder `Span` from `llamabot.recorder`

## Related Documents

- [High-Level Design](../../high-level-design.md)
- [Loop EARS](./loop-EARS.md)
- [AgentBot LLD](../agentbot/LLD.md) — notebook PocketFlow graph; **unchanged**
- [ToolBot LLD](../toolbot/LLD.md) — single-turn tool selection, not this loop
- [SimpleBot LLD](../simplebot/LLD.md) — shared LiteLLM helpers reused here
