# LlamaBot — High-Level Design

**Created**: 2026-03-28

**Last updated**: 2026-12-02 — `llamabot.agent` phase 1 (async coding-agent loop over LiteLLM messages). `AgentBot` remains the notebook PocketFlow reference graph. See [agent loop LLD](designs/agent/LLD.md) and [AgentBot LLD](designs/agentbot/LLD.md).

## Problem Statement

Researchers and developers need a **Pythonic**, **composable** way to call many LLM providers (via LiteLLM), experiment in notebooks, and ship small apps (CLI, FastAPI, HTMX) without ad-hoc glue code for every project.

## Goals

1. **Unified bot API** — Common patterns for completion, tools, RAG, structure, and agents with consistent message and config handling.
2. **Provider breadth** — Support models exposed through LiteLLM with sensible defaults and overrides.
3. **Composable components** — Messages, docstores, graph stores, tools, memory, and observability as optional building blocks.
4. **Clear reference patterns** — Documented **reference implementations** (including PocketFlow-based agents) that users can copy or replace.

## Non-Goals

- **Being a full application framework** — LlamaBot is a library; apps bring routing, auth, and deployment.
- **Mandating one agent architecture** — Multiple orchestration styles are valid; the library ships **examples** and **reference graphs**, not a single “blessed” agent product.

## Target Users

- **Notebook experimenters** — Quick `SimpleBot` / `ToolBot` / `AgentBot` usage with marimo or Jupyter-style workflows.
- **App builders** — FastAPI + HTMX demos, CLI tools, and bots with streaming and SSE.
- **Maintainers** — Contributors extending bots, components, and docs.

## Architecture Overview

```text
┌─────────────────────────────────────────────────────────────┐
│                      LlamaBot library                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────┐ │
│  │  Bots    │  │Components│  │  CLI /   │  │  Recorder  │ │
│  │ (Simple, │  │ messages,  │  │  helpers │  │  spans,    │ │
│  │  Tool,   │  │ docstore,  │  │          │  │  sqlite    │ │
│  │  Query,  │  │ tools,     │  │          │  │            │ │
│  │  Agent,  │  │ memory     │  │          │  │            │ │
│  │  …)      │  │            │  │          │  │            │ │
│  └──────────┘  └──────────┘  └──────────┘  └────────────┘ │
│         │              │                    LiteLLM         │
│         └──────────────┴──────────────────────► API          │
└─────────────────────────────────────────────────────────────┘
```

**Agent / orchestration:** Two complementary surfaces:

- `llamabot.agent` — daily-driver **coding-agent loop** (LiteLLM message list, parallel tools, typed events). See [agent loop LLD](designs/agent/LLD.md).
- `AgentBot` — **reference** PocketFlow graph (decide → tool → loopback) for notebooks. See the AgentBot feature LLD.

## Key Design Decisions

### Decision 1: LiteLLM as the single provider surface

**Choice**: Route completions through LiteLLM.

**Rationale**: One integration point for many providers and options; aligns with LlamaBot’s “all models LiteLLM supports” goal.

### Decision 2: PocketFlow for agent graph orchestration

**Choice**: Use PocketFlow `Flow` / `AsyncFlow` for the default `AgentBot` topology.

**Rationale**: Explicit graph, routing labels, and loopback without a custom scheduler; users can fork or replace `DecideNode` / edges.

### Decision 3: Tool routing via `ToolBot` / `AsyncToolBot` inside `DecideNode`

**Choice**: The sync graph uses `ToolBot.__call__`; the async graph uses `AsyncToolBot.__call__` with `acompletion`, both single-turn tool-calling.

**Rationale**: Reuses the same message and schema plumbing as `ToolBot`; async entrypoint matches other `Async*` bots.

### Decision 4: `llamabot.agent` as the coding-agent loop; `AgentBot` stays for notebooks

**Choice**: New package `llamabot.agent` runs an async LiteLLM tool loop (`tool_choice="auto"`, real chat messages, parallel tools, event stream). `AgentBot` is unchanged.

**Rationale**: A daily-driver coding agent needs a transcript the provider understands (assistant `tool_calls` + tool results), streaming events for a TUI/ACP CLI, and cancellation that keeps history valid. PocketFlow string memory cannot do that without a rewrite. Keeping `AgentBot` avoids breaking notebook graphs while phases 2–4 add coding tools, JSONL sessions, and `llamabot agent run` / `acp`.

## Risks and Mitigations

| Risk | Mitigation |
| ---- | ---------- |
| Confusion between “AgentBot” and “the only agent” | Document AgentBot as **notebook reference graph**; document `llamabot.agent` as the coding-agent loop (`designs/agent`). |
| Sync/async drift | Parallel `Async*` bots and async completion paths where supported; document in LLDs. |

## Related Designs

Bot types (each has its own LLD + EARS under `designs/<bot>/`):

- [SimpleBot (LLD)](designs/simplebot/LLD.md)
- [StructuredBot (LLD)](designs/structuredbot/LLD.md)
- [ToolBot (LLD)](designs/toolbot/LLD.md)
- [QueryBot (LLD)](designs/querybot/LLD.md)
- [AgentBot — reference PocketFlow graph (LLD)](designs/agentbot/LLD.md)
- [Coding agent loop — `llamabot.agent` (LLD)](designs/agent/LLD.md)

Cross-cutting infrastructure (each has its own LLD under `designs/<feature>/`):

- [Graph store — LadybugDB and NetworkX (LLD)](designs/graphstore/LLD.md)
- [Release pipeline — PR-based, ruleset-compatible (LLD)](designs/release-pipeline/LLD.md)
- [Git CLI worktree-safe path resolution (LLD)](designs/git-cli/LLD.md)
- [Embedded document stores — SQLite-vec and DuckDB (LLD)](designs/docstore/LLD.md)
- [Unified chat memory (topic note)](design/unified_chat_memory.md)
- [Observability (topic note)](design/observability.md)
- [Log viewer (topic note)](design/log_viewer.md)
- [Agents build own tools (topic note)](design/agents-build-own-tools.md)
