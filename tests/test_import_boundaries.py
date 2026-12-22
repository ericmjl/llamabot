"""Boundary tests for optional-extras import isolation.

These tests enforce the import structure contract documented in
``docs/designs/import-structure/LLD.md``: importing core surfaces must never
pull optional-extra dependencies into the process, the CLI registers with
core dependencies only, and missing extras produce friendly errors that
name the extras group to install.

Every probe runs in a fresh subprocess so that imports from earlier tests
cannot mask a violation.
"""

import json
import subprocess
import sys

import pytest

# Modules owned by optional extras. None of these may load when a core
# surface is imported.
HEAVY_MODULES = [
    "lancedb",
    "fastapi",
    "pocketflow",
    "networkx",
    "PIL",
    "fastmcp",
    "docker",
    "ladybug",
    "duckdb",
    "sqlite_vec",
    "turbovec",
    "sentence_transformers",
    "panel",
    "uvicorn",
    "starlette",
    "chromadb",
    "chonkie",
    "pdfminer",
]

# The CLI app must additionally avoid its own extras' dependencies at
# registration time. Note: "rich" is not asserted because core third-party
# dependencies (httpx) opportunistically import it when it happens to be
# installed; on a core-only install it is simply absent.
CLI_ONLY_MODULES = HEAVY_MODULES + [
    "git",
    "requests",
    "nbformat",
    "frontmatter",
    "openai",
    "pyperclip",
]


PROBE_TEMPLATE = (
    "import json, sys, time; "
    "t0 = time.perf_counter(); "
    "{import_stmt}; "
    "elapsed = time.perf_counter() - t0; "
    "print(json.dumps({{'elapsed': elapsed, 'modules': sorted(sys.modules)}}))"
)


def run_probe(import_stmt: str) -> tuple[float, set[str]]:
    """Import a symbol in a fresh interpreter and report timing and modules.

    :param import_stmt: The import statement to execute.
    :return: Wall-clock seconds for the import and the set of loaded
        top-level module names.
    """
    result = subprocess.run(
        [sys.executable, "-c", PROBE_TEMPLATE.format(import_stmt=import_stmt)],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout.strip())
    modules = {name.split(".")[0] for name in payload["modules"]}
    return payload["elapsed"], modules


def run_probe_with_blocked_modules(import_stmt: str, blocked: list[str]) -> None:
    """Run an import probe with selected modules made unimportable.

    Installs a meta-path finder that rejects the given top-level module
    names, simulating an environment without the corresponding extras, and
    asserts the import statement succeeds anyway.

    :param import_stmt: The import statement to execute.
    :param blocked: Top-level module names to make unimportable.
    """
    blocker = (
        "import sys\n"
        f"_BLOCKED = {blocked!r}\n"
        "class _Blocker:\n"
        "    def find_module(self, name, path=None):\n"
        "        if name.split('.')[0] in _BLOCKED:\n"
        "            raise ImportError(f'{name} is blocked for this probe')\n"
        "        return None\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in _BLOCKED:\n"
        "            raise ImportError(f'{name} is blocked for this probe')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
    )
    script = blocker + import_stmt
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert (
        result.returncode == 0
    ), f"import probe failed with blocked modules {blocked}:\n{result.stderr}"


# @spec IMP-BND-001
def test_bare_import_pulls_no_heavy_modules():
    """import llamabot must succeed with all optional extras blocked."""
    run_probe_with_blocked_modules("import llamabot", blocked=HEAVY_MODULES)


# @spec IMP-TIME-001
def test_bare_import_time_budget():
    """import llamabot must stay under 0.5 s in a fresh interpreter."""
    elapsed, _ = run_probe("import llamabot")
    assert elapsed < 0.5, f"import llamabot took {elapsed:.3f}s"


# @spec IMP-BND-002
def test_core_bots_pull_no_heavy_modules():
    """Core bots and helpers must import with every optional extra blocked."""
    probe = (
        "from llamabot import "
        "SimpleBot, AsyncSimpleBot, StructuredBot, ToolBot, QueryBot, "
        "ChatMemory, prompt, system, user, Experiment, metric, span"
    )
    run_probe_with_blocked_modules(probe, blocked=HEAVY_MODULES)


# @spec IMP-TIME-002
def test_core_bots_time_budget():
    """Importing the core bot surface must stay under 1.5 s."""
    probe = (
        "from llamabot import "
        "SimpleBot, AsyncSimpleBot, StructuredBot, ToolBot, QueryBot, "
        "ChatMemory, prompt, system, user, Experiment, metric, span"
    )
    elapsed, _ = run_probe(probe)
    assert elapsed < 1.5, f"core bot imports took {elapsed:.3f}s"


# @spec IMP-BND-004
def test_imagebot_imports_without_pillow():
    """ImageBot must import without pillow; only saving needs it."""
    run_probe_with_blocked_modules("from llamabot import ImageBot", blocked=["PIL"])


# @spec IMP-BND-003
def test_cli_app_registers_with_core_dependencies_only():
    """The CLI app must import with CLI-extra and all other extras blocked."""
    run_probe_with_blocked_modules(
        "from llamabot.cli import app", blocked=CLI_ONLY_MODULES
    )


# @spec IMP-CLI-001
def test_cli_app_time_budget():
    """Importing the CLI app must stay under 1.5 s."""
    elapsed, _ = run_probe("from llamabot.cli import app")
    assert elapsed < 1.5, f"llamabot.cli import took {elapsed:.3f}s"


# @spec IMP-CLI-001
def test_cli_app_imports_without_cli_extra_dependencies():
    """The CLI app must import even when CLI-extra dependencies are missing."""
    run_probe_with_blocked_modules(
        "from llamabot.cli import app",
        blocked=["rich", "git", "nbformat", "frontmatter", "pyperclip", "openai"],
    )


# @spec IMP-BND-005
def test_nodeify_import_blocked_pocketflow_names_extra():
    """Blocking pocketflow must turn nodeify access into a friendly error."""
    probe = (
        "try:\n"
        "    from llamabot import nodeify\n"
        "    raise SystemExit('expected ImportError')\n"
        "except ImportError as e:\n"
        "    assert 'llamabot[agent]' in str(e), f'bad message: {e}'\n"
    )
    run_probe_with_blocked_modules(probe, blocked=["pocketflow"])


# @spec IMP-BND-006
def test_async_agentbot_blocked_pocketflow_names_extra():
    """AsyncAgentBot without pocketflow must name the agent extra."""
    probe = (
        "try:\n"
        "    from llamabot import AsyncAgentBot\n"
        "    raise SystemExit('expected ImportError')\n"
        "except ImportError as e:\n"
        "    assert 'llamabot[agent]' in str(e), f'bad message: {e}'\n"
    )
    run_probe_with_blocked_modules(probe, blocked=["pocketflow"])


# @spec IMP-BND-007
def test_mcp_manager_imports_without_pocketflow():
    """The MCP manager must import even when pocketflow is missing."""
    run_probe_with_blocked_modules(
        "import llamabot.mcp.manager", blocked=["pocketflow"]
    )


# @spec IMP-BND-008
def test_require_extra_names_extra_in_error():
    """require_extra must name the extras group for missing modules."""
    probe = (
        "from llamabot.utils import require_extra\n"
        "try:\n"
        "    require_extra('rag', 'definitely_not_a_real_module')\n"
        "    raise SystemExit('expected ImportError')\n"
        "except ImportError as e:\n"
        "    assert 'llamabot[rag]' in str(e), f'bad message: {e}'\n"
    )
    run_probe_with_blocked_modules(probe, blocked=["definitely_not_a_real_module"])


# @spec IMP-BND-008
def test_require_extra_returns_imported_module():
    """require_extra returns the module when it is importable."""
    import llamabot.utils

    module = llamabot.utils.require_extra("core", "json")
    assert module.__name__ == "json"


# @spec IMP-BND-009
def test_history_component_removed():
    """components.history is gone; chromadb must not be referenced anywhere."""
    import pathlib

    import llamabot

    llamabot_dir = pathlib.Path(llamabot.__file__).parent
    assert not (llamabot_dir / "components" / "history.py").exists()
    for path in llamabot_dir.rglob("*.py"):
        assert "chromadb" not in path.read_text(), f"chromadb referenced in {path}"


if __name__ == "__main__":
    pytest.main([__file__])
