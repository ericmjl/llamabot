# Import boundaries EARS

## Related Documents

- [Import structure LLD](./LLD.md)

IDs prefixed `IMP`. Status markers: `[x]` implemented, `[ ]` open.

## Import time

- [x] `IMP-TIME-001` — When the user runs `import llamabot` in a fresh interpreter, the import shall complete in under 0.5 seconds.
- [x] `IMP-TIME-002` — When the user imports a core bot symbol (for example `SimpleBot`) in a fresh interpreter, the import shall complete in under 1.5 seconds.

## Import boundaries

- [x] `IMP-BND-001` — When `import llamabot` completes, no module from the optional-extras heavy set (lancedb, fastapi, pocketflow, networkx, PIL, fastmcp, docker, ladybug, duckdb, sqlite_vec, turbovec, sentence_transformers, panel, uvicorn, starlette, chromadb) shall be present in `sys.modules`.
- [x] `IMP-BND-002` — When the user imports a core bot (`SimpleBot`, `StructuredBot`, `ToolBot`, `ChatMemory`, `QueryBot`) or the `prompt`/`tool`/recorder symbols, no module from the optional-extras heavy set shall be present in `sys.modules`.
- [x] `IMP-BND-003` — When the user imports `llamabot.cli.app`, no module from the optional-extras heavy set, nor `rich`, `git`, `requests`, `nbformat`, `frontmatter`, `openai`, or `pyperclip`, shall be present in `sys.modules`.
- [x] `IMP-BND-004` — When the user imports `ImageBot` without pillow installed, the import shall succeed; when `ImageReference.save()` is then called, the system shall raise `ImportError` whose message names `llamabot[image]`.
- [x] `IMP-BND-005` — When the user accesses `nodeify` without pocketflow installed, the system shall raise `ImportError` whose message names `llamabot[agent]`.
- [x] `IMP-BND-006` — When the user imports `AsyncAgentBot` without pocketflow installed, the system shall raise `ImportError` whose message names `llamabot[agent]`.
- [x] `IMP-BND-007` — When the user imports `llamabot.mcp.manager` without pocketflow installed, the import shall succeed.
- [x] `IMP-BND-008` — When `require_extra()` is called for a module that is not installed, the raised `ImportError` message shall contain `llamabot[<extra>]`.
- [x] `IMP-BND-009` — The system shall not contain `components/history.py`, and no module of the package shall reference chromadb.

## CLI

- [x] `IMP-CLI-001` — When the user runs `llamabot --help` on a core-only install (no extras), the command shall succeed.
- [x] `IMP-CLI-002` — When the user imports any `llamabot.cli` subcommand module, only core dependencies shall load at import time; command-specific dependencies load inside their callbacks.
