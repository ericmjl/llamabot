"""Guard LlamaBot's declared Python version floor and CI matrix."""

from pathlib import Path
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PR_TESTS_WORKFLOW = REPO_ROOT / ".github/workflows/pr-tests.yaml"
SUPPORTED_PYTHON = ">=3.13,<3.15"
SUPPORTED_MINORS = ("3.13", "3.14")
DROPPED_MINORS = ("3.10", "3.11", "3.12", "3.15")


def load_pyproject() -> dict:
    """Parse the repository ``pyproject.toml``.

    :return: Parsed TOML table.
    """
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def test_pyproject_targets_supported_python_minors() -> None:
    """Packaging metadata, tool targets, and pixi envs must track the 3.13-3.14 window.

    The floor is latest CPython (3.15) minus two minors. The ceiling is
    ``<3.15`` because litellm 1.82.6 depends on fastuuid, whose PyO3 0.26
    build rejects interpreters newer than 3.14.
    """
    project = load_pyproject()["project"]
    assert project["requires-python"] == SUPPORTED_PYTHON
    for minor in SUPPORTED_MINORS:
        assert f"Programming Language :: Python :: {minor}" in project["classifiers"]
    for minor in DROPPED_MINORS:
        assert (
            f"Programming Language :: Python :: {minor}" not in project["classifiers"]
        )

    tools = load_pyproject()["tool"]
    assert tools["black"]["target-version"] == ["py313"]
    assert tools["ruff"]["target-version"] == "py313"
    assert tools["mypy"]["python_version"] == "3.13"

    # Pixi omits osx-64 because torch has no Intel Mac wheels, and pins the
    # two supported minors as test environments.
    assert "osx-64" not in tools["pixi"]["workspace"]["platforms"]
    assert "osx-arm64" in tools["pixi"]["workspace"]["platforms"]
    assert "linux-64" in tools["pixi"]["workspace"]["platforms"]
    assert tools["pixi"]["dependencies"]["python"] == SUPPORTED_PYTHON
    assert tools["pixi"]["feature"]["py313"]["dependencies"]["python"] == "3.13.*"
    assert tools["pixi"]["feature"]["py314"]["dependencies"]["python"] == "3.14.*"
    assert "py315" not in tools["pixi"]["feature"]
    assert "py313" in tools["pixi"]["environments"]
    assert "py314" in tools["pixi"]["environments"]
    assert "py315" not in tools["pixi"]["environments"]


def test_pr_tests_matrix_covers_supported_minors() -> None:
    """PR CI job names must encode 3.13 and 3.14, not 3.12 or 3.15."""
    text = PR_TESTS_WORKFLOW.read_text(encoding="utf-8")
    assert "python-version: ['3.13', '3.14']" in text
    assert "'3.12'" not in text
    assert "'3.15'" not in text
    assert "pixi-version: v0.85.0" in text
