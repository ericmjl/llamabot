"""
This module contains tests for the llamabot.file_finder module.

It tests the following functions:
- recursive_find
- check_in_git_repo
- read_file
"""

import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llamabot.file_finder import check_in_git_repo, read_file, recursive_find


def test_recursive_find():
    """recursive_find walks nested directories and matches by extension."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        # Empty directory finds nothing.
        assert recursive_find(root, ".py") == []

        # A single flat file is found.
        single = root / "module.py"
        single.touch()
        assert recursive_find(root, ".py") == [single]

        # A nested file is found too.
        nested_dir = root / "nested"
        nested_dir.mkdir()
        nested = nested_dir / "impl.md"
        nested.touch()
        assert recursive_find(root, ".md") == [nested]

        # Flat and nested matches both come back for the same extension.
        nested_py = nested_dir / "helper.py"
        nested_py.touch()
        assert set(recursive_find(root, ".py")) == {single, nested_py}


def test_check_in_git_repo_true():
    """
    Test check_in_git_repo returns True when git command returns 'true'.
    """
    subprocess.check_output = MagicMock(return_value=b"true\n")
    assert check_in_git_repo("some_path") is True


def test_check_in_git_repo_false():
    """
    Test check_in_git_repo returns False when git command returns 'false'.
    """
    subprocess.check_output = MagicMock(return_value=b"false\n")
    assert check_in_git_repo("some_path") is False


def test_check_in_git_repo_error():
    """
    Test check_in_git_repo raises an exception when git command raises an exception.
    """
    subprocess.check_output = MagicMock(
        side_effect=subprocess.CalledProcessError(1, "git")
    )
    with pytest.raises(subprocess.CalledProcessError):
        check_in_git_repo("some_path")


def test_read_file_contents():
    """
    Test if read_file returns the correct contents of a file.
    """
    text = "hello file contents"
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(text.encode())
        temp_file_path = Path(temp_file.name)

    assert read_file(temp_file_path) == text
    os.remove(temp_file_path)


def test_read_file_nonexistent_path():
    """
    Test if read_file raises a FileNotFoundError for a nonexistent file path.
    """
    non_existent_path = Path("non_existent_file.txt")

    with pytest.raises(FileNotFoundError):
        read_file(non_existent_path)
