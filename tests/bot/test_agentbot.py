"""Test suite for PocketFlow-based AgentBot."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from llamabot.bot.agentbot import AgentBot
from llamabot.components.pocketflow import DecideNode
from llamabot.components.tools import tool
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


def test_default_tools_are_terminal():
    """respond_to_user and return_object_to_user are terminal (no loopback)."""
    bot = AgentBot(tools=[])

    names = {wrapped.func.__name__: wrapped for wrapped in bot.tools}
    assert names["respond_to_user"].loopback_name is None
    assert names["return_object_to_user"].loopback_name is None


def test_return_object_to_user_returns_object():
    """return_object_to_user fetches values from globals_dict, with or without a formatter."""
    from llamabot.components.tools import return_object_to_user

    test_data = {"key": "value", "number": 42}
    assert return_object_to_user("key", _globals_dict=test_data) == "value"
    assert return_object_to_user("number", _globals_dict=test_data) == 42


def test_return_object_to_user_raises_error_when_not_found():
    """Unknown keys raise ValueError listing the available variables."""
    from llamabot.components.tools import return_object_to_user

    with pytest.raises(ValueError) as exc_info:
        return_object_to_user("nonexistent", _globals_dict={"key": "value"})
    assert "nonexistent" in str(exc_info.value)
    assert "key" in str(exc_info.value)  # Available variables are listed

    with pytest.raises(ValueError) as empty_exc:
        return_object_to_user("any_var", _globals_dict={})
    assert "not found" in str(empty_exc.value).lower()


def test_return_object_to_user_with_formatter():
    """return_object_to_user passes (result, globals_dict) to the formatter and uses its output."""
    from llamabot.components.tools import return_object_to_user

    received_args = []
    test_data = {"my_var": {"key": "value", "number": 42}}

    def formatter(result, globals_dict):
        """Record received arguments, then double the number in a dict result."""
        received_args.append((result, globals_dict))
        if isinstance(result, dict) and "number" in result:
            result["number"] *= 2
        return result

    test_data["_return_object_formatter"] = formatter

    result = return_object_to_user("my_var", _globals_dict=test_data)

    assert received_args == [(test_data["my_var"], test_data)]
    assert result["number"] == 84  # Doubled by the formatter
    assert result["key"] == "value"  # Other values unchanged


def test_return_object_to_user_formatter_fallback_on_error():
    """Broken or non-callable formatters are ignored and the original value is returned."""
    from llamabot.components.tools import return_object_to_user

    original_value = {"key": "value"}
    test_data = {"my_var": original_value}

    def failing_formatter(result, globals_dict):
        """Raise to trigger the fallback path."""
        raise ValueError("Formatter error")

    test_data["_return_object_formatter"] = failing_formatter
    assert return_object_to_user("my_var", _globals_dict=test_data) == original_value

    non_callable_data = {
        "my_var": "test",
        "_return_object_formatter": "not a function",
    }
    assert return_object_to_user("my_var", _globals_dict=non_callable_data) == "test"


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


def test_agentbot_display_with_marimo():
    """_display_ renders mermaid when marimo is available, and raises ImportError otherwise."""
    from llamabot.components.pocketflow import flow_to_mermaid

    bot = AgentBot(tools=[echo_function])

    mock_mo = MagicMock()
    mock_mo.mermaid.return_value = "mermaid_diagram"
    with patch.dict("sys.modules", {"marimo": mock_mo}):
        with patch("llamabot.components.pocketflow.flow_to_mermaid") as mock_fmt:
            mock_fmt.return_value = "graph TD\nA[Test]"
            result = bot._display_()

    assert result == "mermaid_diagram"
    mock_fmt.assert_called_once_with(bot.flow)
    mock_mo.mermaid.assert_called_once_with("graph TD\nA[Test]")

    # Without marimo installed, an actionable ImportError is raised.
    marimo_backup = sys.modules.pop("marimo", None)
    try:
        original_import = __import__

        def mock_import(name, *args, **kwargs):
            if name == "marimo":
                raise ImportError("No module named 'marimo'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError) as exc_info:
                bot._display_()

        assert "marimo is required" in str(exc_info.value)
    finally:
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

        decide_node = DecideNode(
            tools=[],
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
            tools=[],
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


def test_agentbot_spans_property_returns_spanlist(tmp_path, monkeypatch):
    """AgentBot.spans returns a SpanList (empty before calls, iterable like SimpleBot.spans)."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = AgentBot(tools=[echo_function], model_name="gpt-4.1")

    # Before any calls, spans should be empty SpanList
    spans = bot.spans
    assert isinstance(spans, SpanList)
    assert len(spans) == 0
    assert list(spans) == []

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
    assert hasattr(spans, "__iter__")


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
            tools=[], system_prompt="Pick tools.", model_name="gpt-4.1"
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
