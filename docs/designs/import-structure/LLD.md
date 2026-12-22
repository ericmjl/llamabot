# Import Structure and Optional Extras LLD

**Created**: 2026-12-21

**Status**: Implemented

## Related Documents

- [High-Level Design](../high-level-design.md)
- [Import boundaries EARS](./import-boundaries-EARS.md)

## Context

LlamaBot ships as one distribution with optional dependency groups ("extras")
declared in `pyproject.toml`. A user should be able to install only what they
need (`pip install llamabot` for the core, `pip install llamabot[rag]` for
retrieval, and so on). Import times must stay minimal: importing `llamabot` or
any single public symbol must be fast and must never pull an optional-extra
dependency.

The extras already existed and match real feature boundaries. The gap this
design closes is enforcement: a handful of module-level imports crossed extras
and broke per-extra installs.

## Logical groupings

These are the product-level groupings, independent of code layout. Each maps
to one extras entry in `pyproject.toml`.

| Grouping | Surface | Heavy dependencies | Extra |
| --- | --- | --- | --- |
| Core chat | messages, config, SimpleBot, StructuredBot, model capabilities, prompt manager, recorder, experiments | litellm | base install |
| RAG | docstore backends, document processing, QueryBot, precache | lancedb, turbovec, sqlite-vec, duckdb, chonkie, pdfminer, sentence-transformers | `rag` |
| Agents | AgentBot, PocketFlow nodes, Docker sandbox | pocketflow, docker | `agent` |
| Built-in tools | `@tool`, web search, scraping | duckduckgo-search, bs4, requests | `tools` |
| MCP | `llamabot/mcp/`, `mcp_server.py` | fastmcp | `mcp` |
| Chat memory | `components/chat_memory/` | networkx | `chat-memory` |
| Knowledge graphs | `components/graphstore/` | ladybug, networkx, sentence-transformers | `graph` |
| Web UI | FastAPI app, routers, log viewer, Panel chat UI | fastapi, uvicorn, panel | `web` |
| CLI productivity | blog, git, repo, tutorial, docs, notebook, configure commands | rich, gitpython, nbformat, frontmatter, pyperclip | `cli` |
| Image + notebooks | ImageBot; notebook explainer | pillow; ics, modal, ipykernel | `image`, `notebooks` |

## Layering rules

1. **One-way layering.** Core (messages, config, simplebot, structuredbot,
   toolbot, prompt_manager, recorder, experiments, utils) may be imported by
   anything. Extra-backed modules may import core. Core never imports an
   extra-backed module at runtime.
2. **Sanctioned lazy forms only.** Wherever a module needs a dependency from
   another grouping, exactly one of these is allowed:
   - `TYPE_CHECKING` guard (typing only, never executes);
   - function-level import (the house idiom; `logviewer`, `mcp`, `blog`,
     `notebook`, and `chat_memory` already use it);
   - `lazy_loader` attach in `llamabot/__init__.py`.
3. **Friendly missing-dependency errors.** Missing optional dependencies raise
   `ImportError` whose message names the extra, via `llamabot.utils.require_extra(extra, *module_names)`
   or an explicit `try/except` with the same message shape.
4. **CLI registration is eager; dependency loading is lazy.** The Typer app in
   `llamabot/cli/__init__.py` registers all sub-apps at import so `--help` and
   shell completion work, but every command module imports only core
   dependencies at module level. Heavy imports happen inside command callbacks.
   This keeps `llamabot --help` working on a core-only install.

## Import-time budgets

Measured with `tests/test_import_smoke.py` and `tests/test_import_boundaries.py`
(fresh subprocess, wall clock):

- `import llamabot`: under 0.5 s.
- importing any single core bot symbol: under 1.5 s.

## Component changes

| File | Change |
| --- | --- |
| `llamabot/utils.py` | Add `require_extra()` helper. |
| `llamabot/cli/__init__.py` | Move `SimpleBot`/`LanceDBDocStore` imports into `chat()`. |
| `llamabot/cli/configure.py` | Drop the `openai` dependency; the model list sources LiteLLM's `model_cost` catalog instead of the OpenAI API. |
| `llamabot/cli/docs.py` | Move `requests` import into the fetch method. |
| `llamabot/cli/git.py` | Move `rich.console.Console` import into the two functions that use it. |
| `llamabot/cli/repo.py` | Move `git` import into the clone command. |
| `llamabot/prompt_library/diffbot.py` | Move `requests` import into `get_github_diff()`. |
| `llamabot/bot/imagebot.py` | Move `PIL` import into the save method; `ImageBot` imports without pillow. |
| `llamabot/bot/async_agentbot.py` | Wrap `pocketflow` import with a friendly `ImportError` naming `[agent]`. |
| `llamabot/components/pocketflow/nodes.py` | Same friendly wrap for `pocketflow`. |
| `llamabot/mcp/adapter.py` | Move `nodeify` import into the function that uses it; `mcp` no longer requires `agent` to import. |
| `llamabot/components/history.py` | Deleted. It was unreferenced and needed `chromadb`, which no extra declares. |

## Decisions and non-goals

- `openai` was dropped entirely: `llamabot configure default-model` now lists
  chat-capable models from LiteLLM's `model_cost` catalog rather than the
  models available to an OpenAI API key, so the command needs no API key and
  no extra. The trade-off is that the list is LiteLLM's static catalog, not a
  live per-key listing, which LiteLLM cannot provide provider-neutrally.
- The docstore backends were already function-level lazy and are unchanged.
- `components.api` (fastapi) and `components.chatui` (panel) are deliberate
  web-surface modules that nobody imports eagerly; they are unchanged.
- Enforcement tests live in `tests/test_import_boundaries.py`: each check
  runs `import` in a fresh subprocess and asserts that no heavy module from
  another grouping appears in `sys.modules`, plus the time budgets above.
