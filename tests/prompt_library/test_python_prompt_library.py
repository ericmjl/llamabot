"""Tests for the Python prompt library."""

from llamabot.bot.simplebot import SimpleBot
from llamabot.components.messages import BaseMessage
from llamabot.prompt_library.python import codebot, docstring, ghostwriter


def test_codebot_instance():
    """Test that codebot returns a SimpleBot instance."""
    bot = codebot()
    assert isinstance(bot, SimpleBot)


def test_ghostwriter():
    """Test that ghostwriter returns a non-empty message for a sample language."""
    result = ghostwriter("a function that reverses a string", "Python")
    assert isinstance(result, BaseMessage)
    assert result.role == "user"
    assert result.content != ""


def test_docstring():
    """Test that docstring generates a docstring prompt for each style."""
    for style in ("sphinx", "numpy", "google"):
        result = docstring("def add(a, b):\n    return a + b", style)
        assert isinstance(result, BaseMessage)
        assert result.content != ""
