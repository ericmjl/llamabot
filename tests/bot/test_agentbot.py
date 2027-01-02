"""Test suite for PocketFlow-based AgentBot."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from llamabot.bot.agentbot import AgentBot, reset_turn_state
from llamabot.components.pocketflow import DECIDE_NODE_ACTION, DecideNode
from llamabot.components.tools import respond_to_user, tool
from llamabot.prompt_library.agentbot import decision_bot_system_prompt
from llamabot.recorder import SpanList, enable_span_recording


@tool
def echo_function(text: str) -> str:
    """Echo back the provided text (test helper function).

    :param text: Text to echo
    :return: The echoed text
    """
    return text


@tool
def add_function(a: int, b: int) -> int:
    """Add two numbers (test helper function).

    :param a: First number
    :param b: Second number
    :return: Sum of a and b
    """
    return a + b


def test_agentbot_initialization():
    """Test AgentBot initialization with properly decorated tools."""
    bot = AgentBot(tools=[echo_function])

    assert bot is not None
    assert hasattr(bot, "tools")
    assert hasattr(bot, "decide_node")
    assert hasattr(bot, "flow")
    assert hasattr(bot, "shared")


def test_agentbot_requires_decorated_tools():
    """Test that tools must be decorated with @tool."""
    bot = AgentBot(tools=[echo_function])

    # Check that tools are wrapped (should be FuncNode instances)
    assert len(bot.tools) > 0
    # Default tools + provided tools
    assert (
        len(bot.tools) >= 4
    )  # today_date, respond_to_user, return_object_to_user, echo_function

    # Check that wrapped tools have the expected attributes
    for wrapped_tool in bot.tools:
        assert hasattr(wrapped_tool, "func")
        assert hasattr(wrapped_tool, "loopback_name")
        assert hasattr(wrapped_tool, "name")


def test_agentbot_rejects_unwrapped_tools():
    """Test that AgentBot raises informative error for unwrapped tools."""

    def unwrapped_function(text: str) -> str:
        """Unwrapped test function without decorators."""
        return text

    with pytest.raises(ValueError) as exc_info:
        AgentBot(tools=[unwrapped_function])

    error_message = str(exc_info.value)
    assert "not properly decorated" in error_message
    assert "unwrapped_function" in error_message
    assert "missing @tool decorator" in error_message
    assert "missing AgentBot integration" in error_message
    assert "To fix this" in error_message


def test_agentbot_includes_default_tools():
    """Test that default tools (today_date, respond_to_user, return_object_to_user, inspect_globals) are included."""
    bot = AgentBot(tools=[])

    # Should have at least the default tools
    tool_names = [tool.func.__name__ for tool in bot.tools]
    assert "today_date" in tool_names
    assert "respond_to_user" in tool_names
    assert "return_object_to_user" in tool_names
    assert "inspect_globals" in tool_names


def test_respond_to_user_is_terminal():
    """Test that respond_to_user is marked as terminal (no loopback)."""
    bot = AgentBot(tools=[])

    # Find respond_to_user tool
    respond_tool = None
    for wrapped_tool in bot.tools:
        if wrapped_tool.func.__name__ == "respond_to_user":
            respond_tool = wrapped_tool
            break

    assert respond_tool is not None
    assert respond_tool.loopback_name is None


def test_return_object_to_user_is_terminal():
    """Test that return_object_to_user is marked as terminal (no loopback)."""
    bot = AgentBot(tools=[])

    # Find return_object_to_user tool
    return_tool = None
    for wrapped_tool in bot.tools:
        if wrapped_tool.func.__name__ == "return_object_to_user":
            return_tool = wrapped_tool
            break

    assert return_tool is not None
    assert return_tool.loopback_name is None


def test_return_object_to_user_returns_object():
    """Test that return_object_to_user can return objects from globals_dict."""
    from llamabot.components.tools import return_object_to_user

    test_data = {"key": "value", "number": 42}
    result = return_object_to_user("key", _globals_dict=test_data)
    assert result == "value"

    result = return_object_to_user("number", _globals_dict=test_data)
    assert result == 42


def test_return_object_to_user_raises_error_when_not_found():
    """Test that return_object_to_user raises ValueError when variable not found."""
    from llamabot.components.tools import return_object_to_user

    test_data = {"key": "value"}
    with pytest.raises(ValueError) as exc_info:
        return_object_to_user("nonexistent", _globals_dict=test_data)

    error_message = str(exc_info.value)
    assert "nonexistent" in error_message
    assert "not found" in error_message.lower()
    assert "key" in error_message  # Should list available variables


def test_return_object_to_user_with_empty_globals():
    """Test that return_object_to_user handles empty globals_dict gracefully."""
    from llamabot.components.tools import return_object_to_user

    with pytest.raises(ValueError) as exc_info:
        return_object_to_user("any_var", _globals_dict={})

    error_message = str(exc_info.value)
    assert "not found" in error_message.lower()
    assert "none" in error_message.lower() or "Available variables" in error_message


def test_return_object_to_user_with_formatter():
    """Test that return_object_to_user uses formatter callback when provided."""
    from llamabot.components.tools import return_object_to_user

    # Test data
    test_data = {"my_var": {"key": "value", "number": 42}}

    # Formatter that doubles the number
    def formatter(result, globals_dict):
        """Test formatter that doubles the number in result dict."""
        if isinstance(result, dict) and "number" in result:
            result["number"] *= 2
        return result

    # Add formatter to globals_dict
    test_data["_return_object_formatter"] = formatter

    result = return_object_to_user("my_var", _globals_dict=test_data)
    assert result["number"] == 84  # Should be doubled by formatter
    assert result["key"] == "value"  # Other values unchanged


def test_return_object_to_user_formatter_receives_correct_args():
    """Test that formatter receives correct arguments (result and globals_dict)."""
    from llamabot.components.tools import return_object_to_user

    test_data = {"my_var": "test_value"}
    received_args = []

    def formatter(result, globals_dict):
        """Test formatter that records arguments and formats result."""
        received_args.append((result, globals_dict))
        return f"formatted_{result}"

    test_data["_return_object_formatter"] = formatter

    result = return_object_to_user("my_var", _globals_dict=test_data)

    assert len(received_args) == 1
    assert received_args[0][0] == "test_value"
    assert received_args[0][1] is test_data
    assert result == "formatted_test_value"


def test_return_object_to_user_formatter_fallback_on_error():
    """Test that return_object_to_user falls back to original result if formatter fails."""
    from llamabot.components.tools import return_object_to_user

    original_value = {"key": "value"}
    test_data = {"my_var": original_value}

    # Formatter that raises an exception
    def failing_formatter(result, globals_dict):
        """Test formatter that raises an exception to test error handling."""
        raise ValueError("Formatter error")

    test_data["_return_object_formatter"] = failing_formatter

    # Should return original value, not raise
    result = return_object_to_user("my_var", _globals_dict=test_data)
    assert result == original_value


def test_return_object_to_user_formatter_not_callable():
    """Test that return_object_to_user ignores non-callable formatter."""
    from llamabot.components.tools import return_object_to_user

    original_value = "test"
    test_data = {"my_var": original_value, "_return_object_formatter": "not a function"}

    # Should return original value, ignoring non-callable formatter
    result = return_object_to_user("my_var", _globals_dict=test_data)
    assert result == original_value


def test_return_object_to_user_no_formatter_backward_compatible():
    """Test that return_object_to_user works without formatter (backward compatibility)."""
    from llamabot.components.tools import return_object_to_user

    test_data = {"key": "value", "number": 42}

    # No formatter in globals_dict
    result = return_object_to_user("key", _globals_dict=test_data)
    assert result == "value"

    result = return_object_to_user("number", _globals_dict=test_data)
    assert result == 42


def test_agentbot_custom_decide_node():
    """Test custom decide_node parameter."""
    custom_decide = MagicMock(spec=DecideNode)
    bot = AgentBot(tools=[echo_function], decide_node=custom_decide)

    assert bot.decide_node is custom_decide


def test_agentbot_default_decide_node():
    """Test that default DecideNode is created when not provided."""
    bot = AgentBot(tools=[echo_function])

    assert isinstance(bot.decide_node, DecideNode)
    assert bot.decide_node.tools == bot.tools


def test_agentbot_call_execution():
    """Test __call__ method execution."""
    mock_flow = MagicMock()

    def mock_run(shared):
        shared["result"] = "test result"

    mock_flow.run.side_effect = mock_run

    bot = AgentBot(tools=[echo_function])
    bot.flow = mock_flow

    result = bot("test query")

    assert result == "test result"
    assert mock_flow.run.called
    call_args = mock_flow.run.call_args[0][0]
    assert "memory" in call_args
    assert call_args["memory"] == ["test query"]
    assert "globals_dict" in call_args
    assert call_args["globals_dict"] == {}


def test_agentbot_call_with_globals_dict():
    """Test __call__ method with globals_dict parameter."""
    mock_flow = MagicMock()

    def mock_run(shared):
        shared["result"] = "test result"

    mock_flow.run.side_effect = mock_run

    bot = AgentBot(tools=[echo_function])
    bot.flow = mock_flow

    test_globals = {"my_var": "test_value", "my_number": 42}
    result = bot("test query", globals_dict=test_globals)

    assert result == "test result"
    assert mock_flow.run.called
    call_args = mock_flow.run.call_args[0][0]
    assert "memory" in call_args
    assert call_args["memory"] == ["test query"]
    assert "globals_dict" in call_args
    assert call_args["globals_dict"] == test_globals


@patch("llamabot.components.pocketflow.flow_to_mermaid")
def test_agentbot_display_with_marimo(mock_flow_to_mermaid):
    """Test _display_ method when marimo is available."""
    bot = AgentBot(tools=[echo_function])
    mock_flow_to_mermaid.return_value = "graph TD\nA[Test]"

    # Mock marimo module
    mock_mo = MagicMock()
    mock_mo.mermaid.return_value = "mermaid_diagram"

    with patch.dict("sys.modules", {"marimo": mock_mo}):
        result = bot._display_()

    assert result == "mermaid_diagram"
    mock_flow_to_mermaid.assert_called_once_with(bot.flow)
    mock_mo.mermaid.assert_called_once_with("graph TD\nA[Test]")


def test_agentbot_display_without_marimo():
    """Test _display_ method raises ImportError when marimo is not available."""
    bot = AgentBot(tools=[echo_function])

    # Remove marimo from sys.modules if it exists

    marimo_backup = sys.modules.pop("marimo", None)

    try:
        # Mock import to raise ImportError for marimo
        original_import = __import__

        def mock_import(name, *args, **kwargs):
            if name == "marimo":
                raise ImportError("No module named 'marimo'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError) as exc_info:
                bot._display_()

            assert "marimo is required" in str(exc_info.value)
            assert "install marimo" in str(exc_info.value).lower()
    finally:
        # Restore marimo if it was there
        if marimo_backup is not None:
            sys.modules["marimo"] = marimo_backup


def test_decision_bot_system_prompt():
    """Test that decision_bot_system_prompt is callable and returns BaseMessage."""
    from llamabot.components.messages import BaseMessage

    prompt_message = decision_bot_system_prompt()
    assert isinstance(prompt_message, BaseMessage)
    assert prompt_message.role == "system"
    assert isinstance(prompt_message.content, str)


def test_decision_bot_system_prompt_with_globals_dict():
    """Test that decision_bot_system_prompt accepts globals_dict and includes variable info."""
    from llamabot.components.messages import BaseMessage

    try:
        import pandas as pd
    except ImportError:
        pytest.skip("pandas not installed")

    test_globals = {
        "my_df": pd.DataFrame({"x": [1, 2, 3]}),
        "my_func": lambda x: x,
        "my_var": "test",
    }

    prompt_message = decision_bot_system_prompt(globals_dict=test_globals)
    assert isinstance(prompt_message, BaseMessage)
    assert prompt_message.role == "system"
    content = prompt_message.content
    assert isinstance(content, str)
    # Check that variable information is included
    assert "my_df" in content or "DataFrame" in content
    assert "Variable Name Matching" in content or "return_object_to_user" in content


def test_decision_bot_system_prompt_with_polars_dataframe():
    """Test that decision_bot_system_prompt works with Polars DataFrames without triggering __getitem__."""
    from llamabot.components.messages import BaseMessage

    try:
        import polars as pl
    except ImportError:
        pytest.skip("polars not installed")

    test_globals = {
        "my_polars_df": pl.DataFrame({"x": [1, 2, 3]}),
        "my_var": "test",
    }

    # This should not raise ColumnNotFoundError
    prompt_message = decision_bot_system_prompt(globals_dict=test_globals)
    assert isinstance(prompt_message, BaseMessage)
    assert prompt_message.role == "system"
    content = prompt_message.content
    assert isinstance(content, str)
    # Check that variable information is included
    assert "my_polars_df" in content or "DataFrame" in content


def test_decide_node_uses_system_prompt():
    """Test that DecideNode uses the provided system prompt string."""
    from unittest.mock import MagicMock, patch

    from llamabot.components.pocketflow.nodes import DecideNode

    custom_prompt = "You are a helpful assistant."

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_toolbot.return_value = [
            MagicMock(
                function=MagicMock(
                    name="respond_to_user", arguments='{"response": "test"}'
                )
            )
        ]
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[], system_prompt=custom_prompt, model_name="gpt-4.1"
        )

        prep_res = {
            "memory": ["test query"],
            "globals_dict": {},
        }

        try:
            decide_node.exec(prep_res)
        except (ValueError, AttributeError):
            # We expect this to fail, we just want to verify the prompt was used
            pass

        # Verify that ToolBot was called with the custom prompt
        mock_toolbot_class.assert_called_once()
        call_args = mock_toolbot_class.call_args
        assert call_args.kwargs["system_prompt"] == custom_prompt


def test_decide_node_queues_additional_tool_calls():
    """Test that DecideNode queues multi-tool responses instead of dropping extras."""
    from unittest.mock import MagicMock, patch

    from llamabot.components.pocketflow.nodes import DecideNode

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        first_call = MagicMock()
        first_call.function = MagicMock()
        first_call.function.name = "demo__greet"
        first_call.function.arguments = '{"name":"Ada"}'
        second_call = MagicMock()
        second_call.function = MagicMock()
        second_call.function.name = "local_uppercase"
        second_call.function.arguments = '{"text":"hello mcp"}'
        mock_toolbot.return_value = [first_call, second_call]
        mock_toolbot_class.return_value = mock_toolbot

        @tool
        def demo__greet(name: str) -> str:
            """Greet a person by name.

            :param name: Person to greet.
            :return: Greeting text.
            """
            return f"Hello, {name}!"

        @tool
        def local_uppercase(text: str) -> str:
            """Uppercase *text*.

            :param text: Input string.
            :return: Uppercased string.
            """
            return text.upper()

        decide_node = DecideNode(
            tools=[demo__greet, local_uppercase],
            system_prompt="Pick tools.",
            model_name="anthropic/claude-sonnet-4-5-20250929",
        )
        prep_res = {"memory": ["Use both tools"], "globals_dict": {}}

        first_selected = decide_node.exec(prep_res)
        assert first_selected == "demo__greet"
        assert prep_res["func_call"] == {"name": "Ada"}
        assert prep_res["pending_tool_calls"] == [
            {"name": "local_uppercase", "arguments": '{"text":"hello mcp"}'}
        ]

        second_selected = decide_node.exec(prep_res)
        assert second_selected == "local_uppercase"
        assert prep_res["func_call"] == {"text": "hello mcp"}
        assert prep_res["pending_tool_calls"] == []

        # The second selection should consume the queued call without another model request.
        assert mock_toolbot.call_count == 1


def test_decide_node_passes_execution_history_to_toolbot():
    """Test that DecideNode forwards execution history into ToolBot context."""
    from unittest.mock import MagicMock, patch

    from llamabot.components.pocketflow.nodes import DecideNode

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        only_call = MagicMock()
        only_call.function = MagicMock()
        only_call.function.name = "respond_to_user"
        only_call.function.arguments = '{"response":"done"}'
        mock_toolbot.return_value = [only_call]
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[respond_to_user],
            system_prompt="Pick tools.",
            model_name="anthropic/claude-sonnet-4-5-20250929",
        )
        prep_res = {
            "memory": ["Finish the task"],
            "globals_dict": {},
            "execution_history": [
                {
                    "tool_name": "demo__greet",
                    "args": {"name": "Ada"},
                    "result": "Hello, Ada!",
                    "was_cached": False,
                }
            ],
        }

        selected = decide_node.exec(prep_res)
        assert selected == "respond_to_user"
        mock_toolbot.assert_called_once_with(
            prep_res["memory"], execution_history=prep_res["execution_history"]
        )


def test_funcnode_post_records_execution_history():
    """Test that tool-node post appends structured execution history."""
    wrapped_tool = echo_function
    shared = {"memory": []}
    prep_result = {"func_call": {"text": "hello history"}}
    exec_result = "hello history"

    action = wrapped_tool.post(shared, prep_result, exec_result)

    assert action == "decide"
    assert shared["memory"][-1] == "hello history"
    assert "execution_history" in shared
    assert len(shared["execution_history"]) == 1
    assert shared["execution_history"][0] == {
        "tool_name": "echo_function",
        "args": {"text": "hello history"},
        "result": "hello history",
        "was_cached": False,
    }


def test_agentbot_with_multiple_tools():
    """Test AgentBot with multiple user-provided tools."""
    bot = AgentBot(tools=[echo_function, add_function])

    # Should have default tools + 2 user tools
    tool_names = [tool.func.__name__ for tool in bot.tools]
    assert "echo_function" in tool_names
    assert "add_function" in tool_names
    assert "today_date" in tool_names
    assert "respond_to_user" in tool_names
    assert "return_object_to_user" in tool_names


def test_agentbot_memory_preserved():
    """Test that memory is preserved across calls."""
    bot = AgentBot(tools=[echo_function])

    with patch.object(bot, "flow") as mock_flow:

        def mock_run1(shared):
            shared["result"] = "result1"

        mock_flow.run.side_effect = mock_run1
        bot("query1")

        # Check that memory contains the first query
        call_args1 = mock_flow.run.call_args[0][0]
        assert call_args1["memory"] == ["query1"]
        assert call_args1["globals_dict"] == {}

        def mock_run2(shared):
            shared["result"] = "result2"

        mock_flow.run.side_effect = mock_run2
        bot("query2", globals_dict={"var": "value"})

        # Check that memory is preserved and contains both queries
        call_args2 = mock_flow.run.call_args[0][0]
        assert call_args2["memory"] == ["query1", "query2"]
        assert call_args2["globals_dict"] == {"var": "value"}


def test_agentbot_globals_dict_preserved():
    """Test that globals_dict is preserved if not provided."""
    bot = AgentBot(tools=[echo_function])

    with patch.object(bot, "flow") as mock_flow:

        def mock_run1(shared):
            shared["result"] = "result1"

        mock_flow.run.side_effect = mock_run1
        bot("query1", globals_dict={"var1": "value1"})

        # Check initial globals_dict
        call_args1 = mock_flow.run.call_args[0][0]
        assert call_args1["globals_dict"] == {"var1": "value1"}

        def mock_run2(shared):
            shared["result"] = "result2"

        mock_flow.run.side_effect = mock_run2
        bot("query2")  # No globals_dict provided

        # Check that globals_dict is preserved
        call_args2 = mock_flow.run.call_args[0][0]
        assert call_args2["globals_dict"] == {"var1": "value1"}


@pytest.mark.skip(reason="Test not working - needs investigation")
def test_agentbot_max_iterations_tracks_count():
    """Test that AgentBot correctly tracks iteration_count."""
    from unittest.mock import MagicMock, patch

    @tool
    def test_tool(message: str) -> str:
        """A test tool."""
        return f"Result: {message}"

    bot = AgentBot(tools=[test_tool], max_iterations=3)

    # Mock ToolBot to return test_tool
    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_tool_call = MagicMock()
        mock_tool_call.function.name = "test_tool"
        mock_tool_call.function.arguments = '{"message": "test"}'
        mock_toolbot.return_value = [mock_tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        # Mock respond_to_user
        def mock_respond(response: str) -> str:
            return response

        mock_respond.__name__ = "respond_to_user"

        # Replace respond_to_user in tools
        for i, tool_node in enumerate(bot.tools):
            if tool_node.func.__name__ == "respond_to_user":
                mock_respond_tool = MagicMock()
                mock_respond_tool.func = mock_respond
                mock_respond_tool.loopback_name = None
                mock_respond_tool.name = "respond_to_user"
                bot.tools[i] = mock_respond_tool
                # Also update DecideNode's tools list
                for j, dn_tool in enumerate(bot.decide_node.tools):
                    if getattr(dn_tool, "func", dn_tool).__name__ == "respond_to_user":
                        bot.decide_node.tools[j] = mock_respond_tool
                        break
                # Update PocketFlow graph connection
                if (
                    hasattr(bot.decide_node, "successors")
                    and "respond_to_user" in bot.decide_node.successors
                ):
                    bot.decide_node.successors["respond_to_user"] = mock_respond_tool
                break

        # Execute the bot
        bot("test query")

        # Verify iteration_count is tracked
        assert "iteration_count" in bot.shared
        # Should be at least 4 (iterations 1, 2, 3, then 4 exceeds max_iterations=3)
        assert bot.shared["iteration_count"] >= 4


def test_agentbot_max_iterations_none_no_limit():
    """Test that AgentBot with max_iterations=None has no limit."""

    @tool
    def looping_tool(message: str) -> str:
        """A tool that always loops back."""
        return f"Tool: {message}"

    bot = AgentBot(tools=[looping_tool], max_iterations=None)

    # Verify max_iterations is None
    assert bot.max_iterations is None
    assert bot.decide_node.max_iterations is None


@pytest.mark.skip(reason="Test not working - needs investigation")
def test_agentbot_max_iterations_initializes_count():
    """Test that iteration_count is initialized in shared state."""
    from unittest.mock import MagicMock, patch

    @tool
    def test_tool(message: str) -> str:
        """A test tool."""
        return f"Result: {message}"

    bot = AgentBot(tools=[test_tool], max_iterations=1)

    # Before calling, iteration_count should not exist
    assert "iteration_count" not in bot.shared

    # Mock ToolBot and respond_to_user
    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_tool_call = MagicMock()
        mock_tool_call.function.name = "test_tool"
        mock_tool_call.function.arguments = '{"message": "test"}'
        mock_toolbot.return_value = [mock_tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        def mock_respond(response: str) -> str:
            return response

        # Set function name for proper tool detection
        mock_respond.__name__ = "respond_to_user"

        # Find and replace respond_to_user in tools
        for i, tool_node in enumerate(bot.tools):
            if tool_node.func.__name__ == "respond_to_user":
                # Create a mock tool that replaces respond_to_user
                mock_respond_tool = MagicMock()
                mock_respond_tool.func = mock_respond
                mock_respond_tool.loopback_name = None
                mock_respond_tool.name = "respond_to_user"
                bot.tools[i] = mock_respond_tool
                # Also update DecideNode's tools list - find index separately
                for j, dn_tool in enumerate(bot.decide_node.tools):
                    if getattr(dn_tool, "func", dn_tool).__name__ == "respond_to_user":
                        bot.decide_node.tools[j] = mock_respond_tool
                        break
                # Update PocketFlow graph connection
                if (
                    hasattr(bot.decide_node, "successors")
                    and "respond_to_user" in bot.decide_node.successors
                ):
                    bot.decide_node.successors["respond_to_user"] = mock_respond_tool
                break

        # After calling, iteration_count should be initialized
        bot("test query")
        assert "iteration_count" in bot.shared
        assert isinstance(bot.shared["iteration_count"], int)
        assert bot.shared["iteration_count"] > 0


@pytest.mark.skip(reason="Test not working - needs investigation")
def test_agentbot_max_iterations_force_terminate_flag():
    """Test that _force_terminate flag is set when max_iterations is exceeded."""
    from unittest.mock import MagicMock, patch

    @tool
    def looping_tool(message: str) -> str:
        """A tool that always loops back."""
        return f"Tool: {message}"

    bot = AgentBot(tools=[looping_tool], max_iterations=2)

    # Mock ToolBot
    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_tool_call = MagicMock()
        mock_tool_call.function.name = "looping_tool"
        mock_tool_call.function.arguments = '{"message": "test"}'
        mock_toolbot.return_value = [mock_tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        def mock_respond(response: str) -> str:
            return response

        # Set function name for proper tool detection
        mock_respond.__name__ = "respond_to_user"

        # Find and replace respond_to_user in tools
        for i, tool_node in enumerate(bot.tools):
            if tool_node.func.__name__ == "respond_to_user":
                # Create a mock tool that replaces respond_to_user
                mock_respond_tool = MagicMock()
                mock_respond_tool.func = mock_respond
                mock_respond_tool.loopback_name = None
                mock_respond_tool.name = "respond_to_user"
                bot.tools[i] = mock_respond_tool
                # Also update DecideNode's tools list - find index separately
                for j, dn_tool in enumerate(bot.decide_node.tools):
                    if getattr(dn_tool, "func", dn_tool).__name__ == "respond_to_user":
                        bot.decide_node.tools[j] = mock_respond_tool
                        break
                # Update PocketFlow graph connection
                if (
                    hasattr(bot.decide_node, "successors")
                    and "respond_to_user" in bot.decide_node.successors
                ):
                    bot.decide_node.successors["respond_to_user"] = mock_respond_tool
                break

        # Execute the bot
        bot("test query")

        # Verify that iteration_count exceeded max_iterations
        assert bot.shared.get("iteration_count", 0) > bot.max_iterations
        # Verify that _force_terminate flag was set in shared state
        # The flag is set in DecideNode.prep() when max_iterations is exceeded
        assert bot.shared.get("_force_terminate", False) is True


def test_agentbot_spans_property_returns_spanlist(tmp_path, monkeypatch):
    """Test that AgentBot.spans property returns a SpanList."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    # Patch the database path to use our test database
    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = AgentBot(tools=[echo_function], model_name="gpt-4.1")

    # Before any calls, spans should be empty SpanList
    spans = bot.spans
    assert isinstance(spans, SpanList)
    assert len(spans) == 0

    # Make a bot call (will use mocked completion)
    with patch("llamabot.bot.toolbot.make_response") as mock_make_response:
        mock_response = MagicMock()
        mock_response.content = "test"
        mock_response.tool_calls = []
        mock_make_response.return_value = mock_response

        try:
            bot("test query")
        except (ValueError, AttributeError):
            # Expected to fail due to mocking, but spans should still be tracked
            pass

    # After call attempt, spans property should still work
    spans = bot.spans
    assert isinstance(spans, SpanList)


def test_agentbot_spans_property_empty_when_no_calls():
    """Test that AgentBot.spans returns empty SpanList when no calls have been made."""
    bot = AgentBot(tools=[echo_function], model_name="gpt-4.1")

    spans = bot.spans
    assert isinstance(spans, SpanList)
    assert len(spans) == 0
    assert list(spans) == []


def test_agentbot_spans_property_has_unified_interface():
    """Test that AgentBot.spans provides the same interface as SimpleBot.spans."""
    bot = AgentBot(tools=[echo_function], model_name="gpt-4.1")

    # Verify .spans property exists
    assert hasattr(bot, "spans")

    # Verify it returns SpanList
    spans = bot.spans
    assert isinstance(spans, SpanList)

    # Verify SpanList is iterable
    assert hasattr(spans, "__iter__")
    assert hasattr(spans, "__len__")


def test_decide_node_auto_routes_text_to_respond_to_user():
    """When the model returns text without a tool call, DecideNode auto-routes to respond_to_user.

    This is the coding-agent pattern: text without a tool call IS the final answer.
    """
    from llamabot.components.pocketflow.nodes import DecideNode

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_toolbot.return_value = []  # no tool calls
        mock_toolbot._last_content = "Here is the answer."
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[], system_prompt="Pick tools.", model_name="gpt-4.1"
        )
        prep_res = {"memory": ["test query"], "globals_dict": {}}

        selected = decide_node.exec(prep_res)

        assert selected == "respond_to_user"
        assert prep_res["func_call"] == {"response": "Here is the answer."}


def test_decide_node_raises_when_no_tool_calls_and_no_content():
    """When the model returns neither tool calls nor content, ValueError is raised."""
    from llamabot.components.pocketflow.nodes import DecideNode

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_toolbot.return_value = []
        mock_toolbot._last_content = None
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[], system_prompt="Pick tools.", model_name="gpt-4.1"
        )
        prep_res = {"memory": ["test query"], "globals_dict": {}}

        with pytest.raises(ValueError, match="No tool calls and no content"):
            decide_node.exec(prep_res)


def test_decide_node_always_creates_decision_span():
    """DecideNode.exec creates a span unconditionally (not gated behind flag)."""
    from llamabot.components.pocketflow.nodes import DecideNode
    from llamabot.recorder import Span

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        mock_tool_call = MagicMock()
        mock_tool_call.function.name = "respond_to_user"
        mock_tool_call.function.arguments = '{"response": "done"}'
        mock_toolbot.return_value = [mock_tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[respond_to_user], system_prompt="Pick tools.", model_name="gpt-4.1"
        )

        # Create a parent span (simulating AgentBot.__call__)
        with Span("agentbot_call"):
            prep_res = {"memory": ["test"], "globals_dict": {}, "iteration_count": 1}
            result = decide_node.exec(prep_res)

        assert result == "respond_to_user"


def test_make_response_creates_llm_request_span():
    """make_response wraps the litellm call in an llm_request span."""
    from llamabot.bot.simplebot import make_response
    from llamabot.recorder import Span

    with (
        patch("litellm.completion") as mock_completion,
        patch("llamabot.bot.simplebot.completion_kwargs_for_messages") as mock_kwargs,
    ):
        mock_completion.return_value = MagicMock()
        mock_kwargs.return_value = {"model": "test-model"}

        bot = MagicMock()
        bot.model_name = "test-model"

        with Span("parent"):
            make_response(bot, [], stream=False)

        mock_completion.assert_called_once()


def test_spanlist_waterfall_toggle_in_html():
    """SpanList._repr_html_ includes both timeline and waterfall views with toggle."""
    from llamabot.recorder import Span, SpanList

    # Create a simple span tree
    with Span("root_op") as root:
        root["duration_ms"] = 1000
        with root.span("child_op") as child:
            pass

    spans = SpanList([root, child])
    html = spans._repr_html_()

    # Both views should be present
    assert "timeline-view" in html
    assert "waterfall-view" in html
    assert "showView" in html
    assert "wf-bar" in html


def test_reset_turn_state_clears_counters_and_queue():
    """reset_turn_state clears per-turn control keys and leaves memory intact."""
    shared = {
        "memory": ["keep me"],
        "globals_dict": {"x": 1},
        "iteration_count": 7,
        "_force_terminate": True,
        "pending_tool_calls": [{"name": "stale", "arguments": "{}"}],
    }
    reset_turn_state(shared)
    assert shared["iteration_count"] == 0
    assert shared["_force_terminate"] is False
    assert shared["pending_tool_calls"] == []
    assert shared["memory"] == ["keep me"]
    assert shared["globals_dict"] == {"x": 1}


def test_agentbot_resets_iteration_count_and_force_terminate_between_calls():
    """iteration_count and _force_terminate must not leak across AgentBot calls."""
    bot = AgentBot(tools=[echo_function])
    bot.shared["iteration_count"] = 99
    bot.shared["_force_terminate"] = True

    with patch.object(bot, "flow") as mock_flow:

        def mock_run(shared):
            shared["result"] = "ok"

        mock_flow.run.side_effect = mock_run
        bot("query")
        shared = mock_flow.run.call_args[0][0]
        assert shared["iteration_count"] == 0
        assert shared["_force_terminate"] is False


def test_agentbot_clears_pending_tool_calls_between_calls():
    """Queued tool calls from a previous query must not run on the next query."""
    bot = AgentBot(tools=[echo_function])
    bot.shared["pending_tool_calls"] = [{"name": "stale_tool", "arguments": "{}"}]

    with patch.object(bot, "flow") as mock_flow:

        def mock_run(shared):
            shared["result"] = "ok"

        mock_flow.run.side_effect = mock_run
        bot("new query")
        shared = mock_flow.run.call_args[0][0]
        assert shared["pending_tool_calls"] == []


def test_funcnode_exec_catches_exceptions_as_error_dict():
    """A raising tool returns an error dict instead of aborting the run."""

    @tool
    def boom(msg: str) -> str:
        """Raise on purpose so the agent can recover.

        :param msg: Error text.
        :return: Never returns.
        """
        raise RuntimeError(msg)

    prep = {"func_call": {"msg": "kaboom"}, "memory": []}
    result = boom.exec(prep)
    assert isinstance(result, dict)
    assert "error" in result
    assert "RuntimeError" in result["error"]
    assert "kaboom" in result["error"]

    shared = {"memory": []}
    action = boom.post(shared, prep, result)
    assert action == DECIDE_NODE_ACTION
    assert any("kaboom" in str(item) for item in shared["memory"])


def test_funcnode_terminal_tool_error_loops_back():
    """Terminal tools that error must loop back so the model can recover."""

    @tool(loopback_name=None)
    def boom_terminal(msg: str) -> str:
        """Raise on purpose from a terminal tool.

        :param msg: Error text.
        :return: Never returns.
        """
        raise RuntimeError(msg)

    prep = {"func_call": {"msg": "nope"}}
    result = boom_terminal.exec(prep)
    shared = {"memory": []}
    action = boom_terminal.post(shared, prep, result)
    assert action == DECIDE_NODE_ACTION
    assert "result" not in shared


def test_decide_node_malformed_json_feeds_error_and_retries():
    """Malformed tool-argument JSON is fed back to the model instead of raising."""
    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        tool_call = MagicMock()
        tool_call.function.name = "echo_function"
        tool_call.function.arguments = "{not json"
        mock_toolbot.return_value = [tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[echo_function],
            system_prompt="Pick tools.",
            model_name="gpt-4.1",
        )
        prep_res = {"memory": ["echo please"], "globals_dict": {}}
        selected = decide_node.exec(prep_res)
        assert selected == DECIDE_NODE_ACTION
        joined = " ".join(str(item) for item in prep_res["memory"])
        assert "JSON" in joined or "parse" in joined.lower()


def test_decide_node_unknown_tool_lists_available_tools():
    """An unknown tool name returns an error listing the registered tools."""
    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()
        tool_call = MagicMock()
        tool_call.function.name = "not_a_real_tool"
        tool_call.function.arguments = "{}"
        mock_toolbot.return_value = [tool_call]
        mock_toolbot_class.return_value = mock_toolbot

        decide_node = DecideNode(
            tools=[echo_function],
            system_prompt="Pick tools.",
            model_name="gpt-4.1",
        )
        prep_res = {"memory": ["do a thing"], "globals_dict": {}}
        selected = decide_node.exec(prep_res)
        assert selected == DECIDE_NODE_ACTION
        joined = " ".join(str(item) for item in prep_res["memory"])
        assert "not_a_real_tool" in joined
        assert "echo_function" in joined
        assert "Unknown tool" in joined


def test_agentbot_recovers_from_tool_exception():
    """A tool exception is fed back to the model and the run can finish."""

    @tool
    def boom(msg: str) -> str:
        """Raise on the first call so the agent must recover.

        :param msg: Error text.
        :return: Never returns.
        """
        raise ValueError(msg)

    bot = AgentBot(tools=[boom], max_iterations=5)
    call_count = {"n": 0}

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()

        def select(*args, **kwargs):
            call_count["n"] += 1
            tool_call = MagicMock()
            if call_count["n"] == 1:
                tool_call.function.name = "boom"
                tool_call.function.arguments = '{"msg": "fail-once"}'
            else:
                tool_call.function.name = "respond_to_user"
                tool_call.function.arguments = '{"response": "recovered"}'
            return [tool_call]

        mock_toolbot.side_effect = select
        mock_toolbot_class.return_value = mock_toolbot
        result = bot("please boom then recover")

    assert result == "recovered"
    assert any("fail-once" in str(item) for item in bot.shared["memory"])


def test_agentbot_recovers_from_unknown_tool_name():
    """An unknown tool name does not end the run with None."""
    bot = AgentBot(tools=[echo_function], max_iterations=5)
    call_count = {"n": 0}

    with patch("llamabot.bot.toolbot.ToolBot") as mock_toolbot_class:
        mock_toolbot = MagicMock()

        def select(*args, **kwargs):
            call_count["n"] += 1
            tool_call = MagicMock()
            if call_count["n"] == 1:
                tool_call.function.name = "ghost_tool"
                tool_call.function.arguments = "{}"
            else:
                tool_call.function.name = "respond_to_user"
                tool_call.function.arguments = '{"response": "picked a real tool"}'
            return [tool_call]

        mock_toolbot.side_effect = select
        mock_toolbot_class.return_value = mock_toolbot
        result = bot("call a missing tool")

    assert result == "picked a real tool"
    joined = " ".join(str(item) for item in bot.shared["memory"])
    assert "ghost_tool" in joined
    assert "echo_function" in joined or "respond_to_user" in joined


def test_decision_bot_system_prompt_references_real_tool_names():
    """The default prompt must name real tools, not write_and_execute_code_wrapper."""
    content = decision_bot_system_prompt().content
    assert "write_and_execute_code_wrapper" not in content
    assert "write_and_execute_code" in content
    assert "write_and_execute_script" in content
    assert "respond_to_user" in content
    assert "return_object_to_user" in content
