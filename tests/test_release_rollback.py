"""Tests for release-workflow rollback ownership and concurrency grouping."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-python-package.yaml"
ROLLBACK_SCRIPT = REPO_ROOT / "scripts" / "release_rollback.py"

OTHER_RUN_PR_BODY = (
    "Automated release PR for v0.19.21 (version bump + release notes). "
    "Merged automatically once required checks pass; the tag, GitHub release, "
    "and PyPI publish steps then run in run 46748061048 of the Release "
    "Python Package workflow."
)


def load_release_rollback():
    """Load ``scripts/release_rollback.py`` as a module for unit tests.

    :return: The loaded rollback helper module.
    """
    spec = importlib.util.spec_from_file_location("release_rollback", ROLLBACK_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rollback():
    """Provide the rollback helper module."""
    return load_release_rollback()


def test_pr_body_belongs_to_matching_run_id(rollback):
    """A release PR body that names this run is treated as owned by it."""
    assert rollback.pr_body_belongs_to_run(OTHER_RUN_PR_BODY, "46748061048") is True


def test_pr_body_does_not_belong_to_a_different_run(rollback):
    """A PR opened by another release run must never be treated as ours."""
    assert rollback.pr_body_belongs_to_run(OTHER_RUN_PR_BODY, "99999999999") is False


def test_pr_body_does_not_match_run_id_prefix(rollback):
    """Run id 123 must not match a body that mentions run 1234."""
    body = OTHER_RUN_PR_BODY.replace("46748061048", "1234")
    assert rollback.pr_body_belongs_to_run(body, "123") is False


def test_empty_pr_body_does_not_belong_to_any_run(rollback):
    """Missing PR text is not evidence that this run created a PR."""
    assert rollback.pr_body_belongs_to_run("", "46748061048") is False
    assert rollback.pr_body_belongs_to_run(None, "46748061048") is False


def test_close_pr_when_body_names_this_run(rollback):
    """Rollback closes the PR only when the body cites this run id."""
    action = rollback.decide_unmerged_rollback(
        run_id="46748061048",
        pr_body=OTHER_RUN_PR_BODY,
        this_run_pushed_branch=True,
    )
    assert action == "close-pr"


def test_overlapping_run_does_not_close_or_delete_other_runs_pr(rollback):
    """The v0.19.21 race: a failed second run must not touch the first run's PR.

    The second run never pushed ``release/v0.19.21`` (non-fast-forward) and
    therefore never opened a PR. Looking up the branch still finds the first
    run's PR. Rollback must skip rather than close that PR or delete its branch.
    """
    action = rollback.decide_unmerged_rollback(
        run_id="99999999999",
        pr_body=OTHER_RUN_PR_BODY,
        this_run_pushed_branch=False,
    )
    assert action == "skip"


def test_skip_when_pr_exists_for_another_run_even_if_this_run_pushed(rollback):
    """A foreign PR on the release branch is never closed or deleted."""
    action = rollback.decide_unmerged_rollback(
        run_id="99999999999",
        pr_body=OTHER_RUN_PR_BODY,
        this_run_pushed_branch=True,
    )
    assert action == "skip"


def test_delete_branch_only_when_this_run_pushed_and_no_pr_exists(rollback):
    """A branch this run pushed, with no PR yet, is safe to delete."""
    action = rollback.decide_unmerged_rollback(
        run_id="46748061048",
        pr_body="",
        this_run_pushed_branch=True,
    )
    assert action == "delete-branch"


def test_do_not_delete_branch_this_run_never_pushed(rollback):
    """A failed push must not delete ``release/vX`` created by another run."""
    action = rollback.decide_unmerged_rollback(
        run_id="99999999999",
        pr_body="",
        this_run_pushed_branch=False,
    )
    assert action == "skip"


def release_workflow_concurrency_block(text: str) -> str:
    """Return the top-level ``concurrency:`` mapping from the workflow YAML.

    :param text: Full workflow file contents.
    :return: The ``concurrency:`` line plus its indented keys.
    """
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line == "concurrency:")
    collected = [lines[start]]
    for line in lines[start + 1 :]:
        if line and not line.startswith((" ", "\t")):
            break
        collected.append(line)
    return "\n".join(collected)


def test_release_workflow_serializes_real_releases_separately_from_pr_dry_runs():
    """Real releases share one group; PR dry runs are isolated per PR."""
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    block = release_workflow_concurrency_block(text)
    assert (
        "group: ${{ github.event_name == 'pull_request' && "
        "format('release-python-package-pr-{0}', github.event.number) || "
        "'release-python-package' }}"
    ) in block
    assert (
        "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in block
    )
    assert "cancel-in-progress: true" not in block


def test_release_workflow_rollback_uses_ownership_script():
    """The rollback step must consult the run-id ownership helper."""
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/release_rollback.py" in text
    assert "github.run_id" in text
    assert "branch_pushed" in text


def test_rollback_script_declares_pep723_metadata():
    """The helper is runnable with ``uv run`` via inline script metadata."""
    text = ROLLBACK_SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("# /// script\n")
    assert "requires-python" in text.split("# ///", 2)[1]


def test_cli_prints_skip_for_another_runs_pr_body():
    """The CLI stdout is the action word used by the workflow case statement."""
    result = subprocess.run(
        [
            sys.executable,
            str(ROLLBACK_SCRIPT),
            "--run-id",
            "99999999999",
            "--this-run-pushed-branch",
            "false",
            "--pr-body-file",
            "-",
        ],
        input=OTHER_RUN_PR_BODY,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "skip"
