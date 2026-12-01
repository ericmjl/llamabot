# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Decide whether a failed release run may close a PR or delete a branch.

A second overlapping release can compute the same version as the first, fail
to push ``release/vX`` (non-fast-forward), and then roll back. Without an
ownership check that rollback would close the first run's PR or delete its
branch. This helper returns an action only for artifacts that belong to the
current GitHub Actions run.

Run with ``uv run scripts/release_rollback.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Literal

RollbackAction = Literal["close-pr", "delete-branch", "skip"]


def pr_body_belongs_to_run(body: str | None, run_id: str) -> bool:
    """Return whether a release PR body attributes the release to ``run_id``.

    The workflow writes the creating run id into the PR body as
    ``run <id> of the Release Python Package workflow``. Matching uses word
    boundaries so that run ``123`` does not match run ``1234``.

    :param body: Pull request body text, or ``None`` if no PR was found.
    :param run_id: GitHub Actions run id for the current workflow run.
    :return: ``True`` when ``body`` cites ``run_id`` as the creating run.
    """
    if not body or not run_id:
        return False
    pattern = rf"\brun {re.escape(run_id)}\b"
    return re.search(pattern, body) is not None


def parse_bool_flag(value: str) -> bool:
    """Parse a CLI boolean from GitHub Actions output or a flag string.

    :param value: Text such as ``true``, ``false``, ``1``, or an empty string.
    :return: ``True`` only for recognized truthy tokens.
    """
    return value.strip().lower() in {"1", "true", "yes", "y"}


def decide_unmerged_rollback(
    *,
    run_id: str,
    pr_body: str | None,
    this_run_pushed_branch: bool,
) -> RollbackAction:
    """Choose how to roll back unmerged release artifacts for this run.

    :param run_id: GitHub Actions run id for the current workflow run.
    :param pr_body: Body of the release PR found by number or branch, if any.
    :param this_run_pushed_branch: Whether this run successfully pushed the
        ``release/vX`` branch.
    :return: ``close-pr`` when the PR belongs to this run, ``delete-branch``
        when this run pushed a branch that has no PR yet, otherwise ``skip``.
    """
    body = (pr_body or "").strip()
    if body:
        if pr_body_belongs_to_run(body, run_id):
            return "close-pr"
        return "skip"
    if this_run_pushed_branch:
        return "delete-branch"
    return "skip"


def read_pr_body(path: str) -> str:
    """Read PR body text from a file path or stdin when ``path`` is ``-``.

    :param path: Filesystem path, or ``-`` to read stdin.
    :return: The file (or stdin) contents.
    """
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Print the rollback action for unmerged release artifacts.

    :param argv: Command-line arguments, or ``None`` to use ``sys.argv``.
    :return: Process exit code (always ``0`` on successful decision).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Decide whether this release run may close a PR or delete a "
            "release branch."
        )
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="GitHub Actions run id for the current workflow run.",
    )
    parser.add_argument(
        "--this-run-pushed-branch",
        default="false",
        help="Whether this run successfully pushed the release branch.",
    )
    parser.add_argument(
        "--pr-body-file",
        default="-",
        help="File with the PR body (default: stdin).",
    )
    args = parser.parse_args(argv)
    action = decide_unmerged_rollback(
        run_id=args.run_id,
        pr_body=read_pr_body(args.pr_body_file),
        this_run_pushed_branch=parse_bool_flag(args.this_run_pushed_branch),
    )
    print(action)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
