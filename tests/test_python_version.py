"""Guard LlamaBot's declared Python version floor and CI matrix."""

from pathlib import Path
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PR_TESTS_WORKFLOW = REPO_ROOT / ".github/workflows/pr-tests.yaml"
SUPPORTED_PYTHON = ">=3.13,<3.16"
SUPPORTED_MINORS = ("3.13", "3.14", "3.15")
DROPPED_MINORS = ("3.10", "3.11", "3.12")


def load_pyproject() -> dict:
    """Parse the repository ``pyproject.toml``.

    :return: Parsed TOML table.
    """
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def test_requires_python_follows_two_minors_behind_policy() -> None:
    """Package metadata must allow 3.13–3.15 and reject older minors."""
    project = load_pyproject()["project"]
    assert project["requires-python"] == SUPPORTED_PYTHON


def test_classifiers_list_supported_python_minors() -> None:
    """PyPI classifiers must name 3.13–3.15 and omit dropped versions."""
    classifiers = load_pyproject()["project"]["classifiers"]
    for minor in SUPPORTED_MINORS:
        assert f"Programming Language :: Python :: {minor}" in classifiers
    for minor in DROPPED_MINORS:
        assert f"Programming Language :: Python :: {minor}" not in classifiers


def test_black_ruff_mypy_target_the_new_floor() -> None:
    """Formatters and type checkers must target Python 3.13."""
    tools = load_pyproject()["tool"]
    assert tools["black"]["target-version"] == ["py313"]
    assert tools["ruff"]["target-version"] == "py313"
    assert tools["mypy"]["python_version"] == "3.13"


def test_pixi_omits_intel_mac_because_torch_has_no_osx64_wheels() -> None:
    """Pixi workspace platforms must not include osx-64.

    Torch no longer publishes Intel Mac wheels, and every pixi environment
    installs llamabot[rag], which depends on sentence-transformers -> torch.
    """
    platforms = load_pyproject()["tool"]["pixi"]["workspace"]["platforms"]
    assert "osx-64" not in platforms
    assert "osx-arm64" in platforms
    assert "linux-64" in platforms


def test_pixi_pins_python_313_314_315_environments() -> None:
    """Pixi must constrain Python and expose per-minor test environments."""
    pixi = load_pyproject()["tool"]["pixi"]
    assert pixi["dependencies"]["python"] == SUPPORTED_PYTHON
    assert pixi["feature"]["py313"]["dependencies"]["python"] == "3.13.*"
    assert pixi["feature"]["py314"]["dependencies"]["python"] == "3.14.*"
    assert pixi["feature"]["py315"]["dependencies"]["python"] == "3.15.*"
    environments = pixi["environments"]
    assert "py313" in environments
    assert "py314" in environments
    assert "py315" in environments
    py315 = environments["py315"]
    assert "linux-64" in py315["platforms"]
    assert "osx-arm64" not in py315["platforms"]
    assert "osx-64" not in py315["platforms"]


def test_pr_tests_matrix_covers_supported_minors() -> None:
    """PR CI job names must encode 3.13, 3.14, and 3.15, not 3.12."""
    text = PR_TESTS_WORKFLOW.read_text(encoding="utf-8")
    assert "python-version: ['3.13', '3.14', '3.15']" in text
    assert "'3.12'" not in text
    # pixi 0.69 rejects per-environment `platforms`; 0.85 is required for py315.
    assert "pixi-version: v0.85.0" in text
