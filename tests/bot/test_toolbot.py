"""Tests for ToolBot."""

import pytest
from unittest.mock import Mock, patch

from llamabot.bot.toolbot import ToolBot
from llamabot.components.tools import write_and_execute_code


@pytest.mark.parametrize(
    ("code", "expected_error"),
    [
        (
            "def test_function():\n    print('hello'\n    return 42",
            ("Syntax error", "SyntaxError"),
        ),
        ("print('hello world')\nx = 42", ("No function definition found",)),
    ],
    ids=["syntax_error", "no_function"],
)
def test_write_and_execute_code_error_paths(code, expected_error):
    """Invalid code returns an error dict instead of raising."""
    wrapper = write_and_execute_code({})
    result = wrapper(code, {})
    assert "error" in result
    assert any(expected in result["error"] for expected in expected_error)
    assert result["result"] is None


def test_write_and_execute_code_successful_execution():
    """Valid code executes and can access globals."""
    wrapper = write_and_execute_code({})

    valid_code = """
def test_function():
    return "Hello, World!"
"""
    result = wrapper(valid_code, {})
    assert result["result"] == "Hello, World!"
    assert result["code"] == valid_code

    code_with_global = """
def test_function():
    return len([1, 2, 3])
"""
    result = wrapper(code_with_global, {})
    assert result["result"] == 3
    assert result["code"] == code_with_global


def test_write_and_execute_code_uses_injected_globals_dict():
    """Test that write_and_execute_code uses _globals_dict when provided."""
    # Create code that accesses a variable from globals
    code_with_variable = """
def test_function():
    return my_variable
"""

    # Create closure globals (empty)
    closure_globals = {}
    wrapper = write_and_execute_code(closure_globals)

    # Create injected globals with a variable
    injected_globals = {"my_variable": 42}

    # Call with _globals_dict - should use injected_globals, not closure_globals
    result = wrapper(code_with_variable, {}, _globals_dict=injected_globals)

    assert result["result"] == 42
    assert "error" not in result

    # Verify that the variable was NOT added to closure_globals
    assert "my_variable" not in closure_globals

    # Verify that the variable IS in injected_globals (execution adds it)
    assert "test_function" in injected_globals


def test_toolbot_initialization():
    """ToolBot wires defaults, extra tools, and chat memory correctly."""
    from llamabot.components.chat_memory import ChatMemory
    from llamabot.components.messages import SystemMessage

    system_prompt = "You are a helpful assistant."
    custom_memory = ChatMemory()
    bot = ToolBot(
        system_prompt=system_prompt,
        model_name="gpt-4.1",
        tools=[write_and_execute_code(globals_dict={})],
        chat_memory=custom_memory,
    )
    assert isinstance(bot.system_prompt, SystemMessage)
    assert bot.system_prompt.content == system_prompt
    assert bot.model_name == "gpt-4.1"
    assert (
        len(bot.tools) == 5
    )  # today_date, respond_to_user, return_object_to_user, inspect_globals, write_and_execute_code_wrapper
    assert "write_and_execute_code_wrapper" in bot.name_to_tool_map
    assert bot.chat_memory is custom_memory

    plain_bot = ToolBot(system_prompt=system_prompt, model_name="gpt-4.1")
    assert len(plain_bot.tools) == 4
    for default_tool in (
        "today_date",
        "respond_to_user",
        "return_object_to_user",
        "inspect_globals",
    ):
        assert default_tool in plain_bot.name_to_tool_map


@patch("llamabot.bot.toolbot.make_response")
@patch("llamabot.bot.toolbot.stream_chunks")
@patch("llamabot.bot.toolbot.extract_tool_calls")
def test_toolbot_call_message_forms(
    mock_extract_tool_calls,
    mock_stream_chunks,
    mock_make_response,
):
    """ToolBot.__call__ accepts strings, lambdas, and callables alike."""
    mock_response = Mock()
    mock_make_response.return_value = mock_response
    mock_stream_chunks.return_value = mock_response
    mock_extract_tool_calls.return_value = []

    bot = ToolBot(
        system_prompt="You are a helpful assistant.",
        model_name="gpt-4.1",
    )

    def get_message():
        """Return a message from a callable function."""
        return "Hello from callable function"

    for message in ["Hello", lambda: "Hello from lambda", get_message]:
        result = bot(message)

        # Verify the call chain for each accepted message form
        mock_make_response.assert_called_once()
        mock_stream_chunks.assert_called_once()
        mock_extract_tool_calls.assert_called_once()
        assert result == []

        mock_make_response.reset_mock()
        mock_stream_chunks.reset_mock()
        mock_extract_tool_calls.reset_mock()


def test_toolbot_call_with_invalid_callable():
    """Test that ToolBot.__call__ raises error for callable that doesn't return string."""
    system_prompt = "You are a helpful assistant."
    bot = ToolBot(
        system_prompt=system_prompt,
        model_name="gpt-4.1",
    )

    # Create a callable function that returns a non-string
    def get_message():
        """Get a message from a callable function."""
        return 42  # Returns int, not string

    # Test that calling the bot with invalid callable raises ValueError
    with pytest.raises(ValueError, match="Callable function must return a string"):
        bot(get_message)
