"""Python version metadata must match the two-minors-behind-latest policy."""

from importlib.metadata import metadata
from pathlib import Path

import tomllib
from packaging.specifiers import SpecifierSet

PYTHON_RANGE = ">=3.13,<3.15"


def test_pyproject_requires_python_matches_policy() -> None:
    """pyproject.toml must require Python 3.13 through 3.14.

    The floor is two minor versions behind the latest CPython release.
    Python 3.15 is excluded because litellm 1.82.6 depends on fastuuid
    0.14.0, which has no cp315 wheel and cannot build against PyO3 0.26.
    """
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == PYTHON_RANGE


def test_installed_requires_python_matches_policy() -> None:
    """The installed distribution must advertise the same Python range."""
    installed = SpecifierSet(metadata("llamabot")["Requires-Python"])
    assert installed == SpecifierSet(PYTHON_RANGE)
