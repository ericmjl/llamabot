"""
This module contains tests for the SimpleBot class and its component functions.

It includes tests for the following:
- SimpleBot initialization
- SimpleBot call method
- make_response function
- stream_chunks function
- extract_tool_calls function
- extract_content function
"""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, call, patch

import pytest
from litellm import ModelResponse
from pydantic import BaseModel

from llamabot.bot.simplebot import (
    SimpleBot,
    extract_content,
    extract_tool_calls,
    make_response,
    stream_chunks,
)
from llamabot.components.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from llamabot.recorder import SpanList, enable_span_recording, get_spans, span


# Helper functions for testing
def create_mock_model_response(
    content: Optional[str] = None, tool_calls: Optional[List[Dict[str, Any]]] = None
) -> MagicMock:
    """Create a mock ModelResponse object for testing.

    :param content: Content to include in the response
    :param tool_calls: Tool calls to include in the response
    :return: A mock ModelResponse object
    """
    mock_response = MagicMock()
    mock_message = MagicMock()
    mock_message.content = content
    mock_message.tool_calls = tool_calls
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    return mock_response


# Tests for SimpleBot initialization
@pytest.mark.parametrize(
    "model_name",
    ["o1-preview", "o1-mini"],
)
def test_simple_bot_init_o1_models(model_name):
    """o1-family models get a HumanMessage system prompt, temperature 1.0, and no streaming."""
    bot = SimpleBot(
        system_prompt="Test prompt",
        temperature=0.7,
        model_name=model_name,
        stream_target="stdout",
        api_key="test-key",
    )

    assert isinstance(bot.system_prompt, HumanMessage)
    assert bot.system_prompt.content == "Test prompt"
    assert bot.temperature == 1.0
    assert bot.stream_target == "none"
    assert bot.model_name == model_name
    assert bot.completion_kwargs == {}


def test_simple_bot_init_standard_models():
    """Standard models keep the SystemMessage, temperature, and stream target."""
    bot = SimpleBot(
        system_prompt="Test prompt",
        temperature=0.7,
        model_name="ollama_chat/gemma2:2b",
        stream_target="stdout",
        json_mode=False,
        api_key="test-key",
    )

    assert isinstance(bot.system_prompt, SystemMessage)
    assert bot.system_prompt.content == "Test prompt"
    assert bot.temperature == 0.7
    assert bot.stream_target == "stdout"
    assert bot.model_name == "ollama_chat/gemma2:2b"
    assert bot.json_mode is False
    assert bot.api_key == "test-key"
    assert bot.completion_kwargs == {}


def test_simple_bot_init_invalid_stream_target():
    """Test that SimpleBot initialization raises ValueError for invalid stream_target."""
    with pytest.raises(ValueError, match="stream_target must be one of"):
        SimpleBot(system_prompt="Test prompt", stream_target="invalid")


# Tests for SimpleBot call method
@patch("llamabot.bot.simplebot.make_response")
@patch("llamabot.bot.simplebot.stream_chunks")
@patch("llamabot.bot.simplebot.extract_tool_calls")
@patch("llamabot.bot.simplebot.extract_content")
@patch("llamabot.recorder.sqlite_log")
def test_simple_bot_call(
    mock_sqlite_log,
    mock_extract_content,
    mock_extract_tool_calls,
    mock_stream_chunks,
    mock_make_response,
):
    """Test the SimpleBot call method wires the helper functions together."""
    # Set up mocks
    mock_response = MagicMock()
    mock_make_response.return_value = mock_response
    mock_stream_chunks.return_value = mock_response
    mock_extract_tool_calls.return_value = []
    mock_extract_content.return_value = "AI response"

    # Create bot and call it
    bot = SimpleBot(system_prompt="Test prompt")
    result = bot("Human message")

    # Check that the correct functions were called
    mock_make_response.assert_called_once()
    mock_stream_chunks.assert_called_once_with(mock_response, target="stdout")
    mock_extract_tool_calls.assert_called_once_with(mock_response)
    mock_extract_content.assert_called_once_with(mock_response)
    mock_sqlite_log.assert_called_once()

    # Check the result
    assert isinstance(result, AIMessage)
    assert result.content == "AI response"
    assert result.tool_calls == []


@patch("llamabot.bot.simplebot.make_response")
@patch("llamabot.bot.simplebot.stream_chunks")
@patch("llamabot.bot.simplebot.extract_tool_calls")
@patch("llamabot.bot.simplebot.extract_content")
@patch("llamabot.recorder.sqlite_log")
def test_simple_bot_call_with_chat_memory(
    mock_sqlite_log,
    mock_extract_content,
    mock_extract_tool_calls,
    mock_stream_chunks,
    mock_make_response,
):
    """Test the SimpleBot call method with chat memory."""
    # Set up mocks
    mock_response = MagicMock()
    mock_make_response.return_value = mock_response
    mock_stream_chunks.return_value = mock_response
    mock_extract_tool_calls.return_value = []
    mock_extract_content.return_value = "AI response"

    # Create mock chat memory
    mock_chat_memory = MagicMock()
    mock_chat_memory.retrieve.return_value = [
        "Previous message 1",
        "Previous message 2",
    ]

    # Create bot and call it
    bot = SimpleBot(system_prompt="Test prompt", memory=mock_chat_memory)
    _ = bot("Human message")

    # Check that chat memory was used
    mock_chat_memory.retrieve.assert_called_once()
    assert mock_chat_memory.append.call_count == 2  # User message + assistant response

    # Check that make_response was called with the correct messages
    args, _ = mock_make_response.call_args
    assert len(args[1]) > 1  # Should include system prompt and memory messages


# Tests for make_response function
@patch("litellm.completion")
def test_make_response_basic(mock_completion):
    """Test the make_response function with basic parameters."""
    # Set up mock
    mock_completion.return_value = "Mock response"

    # Create test data
    bot = SimpleBot(system_prompt="Test prompt")
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    # Call function
    result = make_response(bot, messages)

    # Check result
    assert result == "Mock response"

    # Check that completion was called with the correct parameters
    mock_completion.assert_called_once()
    _, kwargs = mock_completion.call_args
    assert kwargs["model"] == bot.model_name
    assert kwargs["temperature"] == bot.temperature
    assert kwargs["stream"] is True
    assert len(kwargs["messages"]) == 2


@patch("litellm.completion")
def test_make_response_with_mock_response(mock_completion):
    """Test the make_response function with a mock response."""
    # Set up mock
    mock_completion.return_value = "Mock response"

    # Create test data
    bot = SimpleBot(system_prompt="Test prompt", mock_response="Test mock response")
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    # Call function
    _ = make_response(bot, messages)

    # Check that completion was called with the mock_response parameter
    _, kwargs = mock_completion.call_args
    assert kwargs["mock_response"] == "Test mock response"


@patch("litellm.completion")
def test_make_response_with_json_mode(mock_completion):
    """Test the make_response function with JSON mode enabled."""
    # Set up mock
    mock_completion.return_value = "Mock response"

    # Create test Pydantic model
    class TestModel(BaseModel):
        """A test Pydantic model."""

        field1: str
        field2: int

    # Create test data
    bot = SimpleBot(system_prompt="Test prompt", json_mode=True)
    bot.pydantic_model = TestModel
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    # Call function
    _ = make_response(bot, messages)

    # Check that completion was called with the response_format parameter
    _, kwargs = mock_completion.call_args
    assert kwargs["response_format"] == TestModel


@patch("litellm.completion")
def test_make_response_json_mode_requires_valid_pydantic_model(mock_completion):
    """json_mode without a pydantic_model (or with a non-BaseModel) raises ValueError."""
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    bot = SimpleBot(system_prompt="Test prompt", json_mode=True)
    with pytest.raises(ValueError, match="Please set a pydantic_model"):
        make_response(bot, messages)

    bot.pydantic_model = str  # Not a BaseModel
    with pytest.raises(
        ValueError, match="pydantic_model must be a Pydantic BaseModel class"
    ):
        make_response(bot, messages)


@patch("litellm.completion")
def test_make_response_with_tools(mock_completion):
    """Test the make_response function with tools."""
    # Set up mock
    mock_completion.return_value = "Mock response"

    # Create test data
    bot = SimpleBot(system_prompt="Test prompt")
    bot.tools = [{"type": "function", "function": {"name": "test_function"}}]
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    # Call function
    _ = make_response(bot, messages)

    # Check that completion was called with the tools parameter
    _, kwargs = mock_completion.call_args
    assert kwargs["tools"] == bot.tools
    assert kwargs["tool_choice"] == "auto"


@patch("litellm.completion")
def test_make_response_with_custom_tool_choice(mock_completion):
    """Bots can pass tools plus their own tool_choice override."""
    mock_completion.return_value = "Mock response"

    bot = SimpleBot(system_prompt="Test prompt")
    bot.tools = [{"type": "function", "function": {"name": "test_function"}}]
    bot.tool_choice = "none"
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    _ = make_response(bot, messages)

    _, kwargs = mock_completion.call_args
    assert kwargs["tools"] == bot.tools
    assert kwargs["tool_choice"] == "none"


# Tests for stream_chunks function
def test_stream_chunks_with_model_response():
    """Test that stream_chunks returns the input unchanged if it's already a ModelResponse."""
    # Create a minimal real ModelResponse instance
    model_response = ModelResponse(
        id="test-id",
        choices=[
            {
                "message": {
                    "content": "Test content",
                    "role": "assistant",
                },
                "index": 0,
                "finish_reason": "stop",
            }
        ],
        model="test-model",
        object="chat.completion",
        created=1234567890,
    )

    # Call function
    result = stream_chunks(model_response)

    # Check that the result is the same as the input
    assert result == model_response


@patch("builtins.print")
@patch("litellm.stream_chunk_builder")
def test_stream_chunks_stdout(mock_stream_chunk_builder, mock_print):
    """Test the stream_chunks function with stdout target."""
    # Create mock generator
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [MagicMock()]
    mock_chunk1.choices[0].delta = {"content": "Hello"}

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [MagicMock()]
    mock_chunk2.choices[0].delta = {"content": " world"}

    mock_generator = MagicMock()
    mock_generator.__iter__.return_value = [mock_chunk1, mock_chunk2]

    # Call function
    _ = stream_chunks(mock_generator, target="stdout")

    # Check that print was called with the correct parameters
    mock_print.assert_has_calls([call("Hello", end=""), call(" world", end="")])


@patch("litellm.stream_chunk_builder")
def test_stream_chunks_panel(mock_stream_chunk_builder):
    """Test the stream_chunks function with panel target."""
    # Create mock generator
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [MagicMock()]
    mock_chunk1.choices[0].delta = {"content": "Hello"}

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [MagicMock()]
    mock_chunk2.choices[0].delta = {"content": " world"}

    mock_generator = MagicMock()
    mock_generator.__iter__.return_value = [mock_chunk1, mock_chunk2]

    # Call function
    result = stream_chunks(mock_generator, target="panel")

    # Check that the result is a generator
    assert hasattr(result, "__next__")

    # Consume the generator
    result_list = list(result)

    # Check the results
    assert result_list == ["Hello", "Hello world"]


@patch("litellm.stream_chunk_builder")
def test_stream_chunks_api(mock_stream_chunk_builder):
    """The api target yields raw per-chunk deltas without accumulation."""
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [MagicMock()]
    mock_chunk1.choices[0].delta = {"content": "Hello"}

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [MagicMock()]
    mock_chunk2.choices[0].delta = {"content": " world"}

    mock_generator = MagicMock()
    mock_generator.__iter__.return_value = [mock_chunk1, mock_chunk2]

    result = stream_chunks(mock_generator, target="api")

    # Check that the result is a generator
    assert hasattr(result, "__next__")

    result_list = list(result)
    assert result_list == ["Hello", " world"]


# Tests for extract_tool_calls function
def test_extract_tool_calls():
    """extract_tool_calls passes native tool calls through and returns [] when absent."""
    # Native tool calls on the message are returned unchanged
    native_calls = [{"name": "search", "arguments": {"q": "test"}}]
    result = extract_tool_calls(create_mock_model_response(tool_calls=native_calls))
    assert result == native_calls

    # No tool calls yields an empty list
    assert extract_tool_calls(create_mock_model_response(tool_calls=None)) == []


def test_extract_tool_calls_from_json_content_with_tools_wrapper():
    """Test extract_tool_calls parses JSON content with {"tools": [...]} wrapper and "parameters" key."""
    from llamabot.bot.simplebot import extract_tool_calls
    import json

    # Create mock response with JSON content in the format some Ollama models return
    json_content = json.dumps(
        {
            "tools": [
                {
                    "name": "list_uploaded_files",
                    "description": "List all uploaded files available for processing.",
                    "parameters": {},
                },
                {
                    "name": "process_receipt",
                    "description": "Process a receipt PDF or image and extract structured data.",
                    "parameters": {"file_path": "/tmp/test.pdf"},
                },
            ]
        }
    )

    mock_response = create_mock_model_response(content=json_content, tool_calls=None)

    # Call function
    result = extract_tool_calls(mock_response)

    # Check that we got 2 tool calls
    assert len(result) == 2
    assert result[0].function.name == "list_uploaded_files"
    assert result[1].function.name == "process_receipt"
    # Check that parameters were parsed correctly
    process_receipt_args = json.loads(result[1].function.arguments)
    assert process_receipt_args == {"file_path": "/tmp/test.pdf"}


def test_extract_tool_calls_from_json_content_with_parameters_key():
    """Test extract_tool_calls parses JSON content with "parameters" instead of "arguments"."""
    from llamabot.bot.simplebot import extract_tool_calls
    import json

    # Create mock response with JSON content using "parameters" key
    json_content = json.dumps(
        {"name": "process_receipt", "parameters": {"file_path": "/tmp/test.pdf"}}
    )

    mock_response = create_mock_model_response(content=json_content, tool_calls=None)

    # Call function
    result = extract_tool_calls(mock_response)

    # Check that we got 1 tool call
    assert len(result) == 1
    assert result[0].function.name == "process_receipt"
    # Check that parameters were parsed correctly
    args = json.loads(result[0].function.arguments)
    assert args == {"file_path": "/tmp/test.pdf"}


# Tests for extract_content function
def test_extract_content():
    """extract_content returns the message content, or the empty string when absent."""
    assert extract_content(create_mock_model_response(content=None)) == ""
    assert (
        extract_content(create_mock_model_response(content="Hello world"))
        == "Hello world"
    )


# Tests for bot span tracking
def test_bot_tracks_multiple_trace_ids(tmp_path, monkeypatch):
    """Test that a bot call per invocation gets its own trace id and that
    display_spans() and .spans surface spans from all calls."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = SimpleBot(system_prompt="Test prompt", mock_response="Response")

    # Before any calls: empty SpanList and empty display.
    spans = bot.spans
    assert isinstance(spans, SpanList)
    assert len(spans) == 0
    assert "No spans to display" in bot.display_spans()

    # Make multiple bot calls.
    bot("First call")
    bot("Second call")
    bot("Third call")

    # All calls are tracked with unique trace ids.
    assert len(bot._trace_ids) == 3
    assert len(set(bot._trace_ids)) == 3

    # Each call's trace has spans rooted at a span named after the variable.
    for trace_id in bot._trace_ids:
        call_spans = get_spans(trace_id=trace_id, db_path=db_path)
        assert len(call_spans) > 0
        root_spans = [s for s in call_spans if s.parent_span_id is None]
        assert len(root_spans) == 1
        assert root_spans[0].operation_name == "bot"

    # The .spans property aggregates all calls and matches the trace ids.
    spans = bot.spans
    assert isinstance(spans, SpanList)
    assert len(spans) >= 3
    assert {s.trace_id for s in spans} == set(bot._trace_ids)

    # display_spans() renders spans from every call.
    html = bot.display_spans()
    for span_obj in spans:
        assert span_obj.span_id in html or span_obj.operation_name in html


def test_bot_spans_exclude_manual_spans(tmp_path, monkeypatch):
    """Bot traces stay separate from manual spans created before or after a call."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    from llamabot.recorder import current_trace_id_var

    # A manual span created BEFORE the bot call must not leak into the bot's
    # trace: the bot always creates its own trace id.
    current_trace_id_var.set(None)
    with span("pre_existing_operation", db_path=db_path) as pre_span:
        pre_span["user_id"] = 123
        with pre_span.span("nested_operation") as nested_span:
            nested_span["nested"] = True

    bot = SimpleBot(system_prompt="Test prompt", mock_response="Response")
    bot("Bot call")

    assert len(bot._trace_ids) == 1
    assert bot._trace_ids[0] != pre_span.trace_id

    bot_spans = get_spans(trace_id=bot._trace_ids[0], db_path=db_path)
    pre_spans = get_spans(trace_id=pre_span.trace_id, db_path=db_path)
    assert {s.span_id for s in bot_spans}.isdisjoint({s.span_id for s in pre_spans})
    bot_html = bot.display_spans()
    assert "pre_existing_operation" not in bot_html
    assert nested_span.span_id not in bot_html

    # A manual span created AFTER the bot call must not inherit the bot's
    # trace id either (the root span clears the context on exit).
    with span("manual_operation", db_path=db_path) as manual_span:
        pass
    assert manual_span.trace_id != bot._trace_ids[0]
    assert manual_span.trace_id not in bot._trace_ids
    assert manual_span.span_id not in bot_html
    post_spans = get_spans(trace_id=manual_span.trace_id, db_path=db_path)
    assert {s.span_id for s in bot_spans}.isdisjoint({s.span_id for s in post_spans})


def test_nested_spans_preserve_trace_id(tmp_path, monkeypatch):
    """Test that nested spans within bot call preserve trace_id."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = SimpleBot(system_prompt="Test prompt", mock_response="Response")

    # Make a bot call
    bot("Bot call")

    bot_trace_id = bot._trace_ids[0]

    # Verify all spans from bot call share the same trace_id
    bot_spans = get_spans(trace_id=bot_trace_id, db_path=db_path)
    assert len(bot_spans) > 0
    for span_obj in bot_spans:
        assert span_obj.trace_id == bot_trace_id

    # Verify bot span has query and response attributes (no longer nested spans)
    # Bot span should use variable name "bot" instead of generic "simplebot_call"
    operation_names = {s.operation_name for s in bot_spans}
    assert "bot" in operation_names
    bot_span = [s for s in bot_spans if s.operation_name == "bot"][0]
    assert "query" in bot_span.attributes or "response" in bot_span.attributes


def test_bot_creates_child_span_when_called_in_span_context(tmp_path, monkeypatch):
    """Test that bot creates child spans when called within a span context."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = SimpleBot(system_prompt="Test prompt", mock_response="Response")

    # Call bot within a span context
    with span("parent_operation", db_path=db_path):
        bot("Bot call within span")

    # Verify spans were created
    spans = get_spans(db_path=db_path)
    span_dict = {s.operation_name: s for s in spans}

    # Check that parent span exists
    assert "parent_operation" in span_dict
    parent = span_dict["parent_operation"]

    # Check that bot created a child span (using variable name "bot")
    assert "bot" in span_dict
    bot_span = span_dict["bot"]

    # Verify parent-child relationship
    assert bot_span.parent_span_id == parent.span_id
    assert bot_span.trace_id == parent.trace_id

    # Bot tracks the parent trace id so display_spans() can show its span.
    assert parent.trace_id in bot._trace_ids

    html = bot.display_spans()
    assert "bot" in html
    assert bot_span.span_id in html


def test_bot_uses_variable_name_in_span(tmp_path, monkeypatch):
    """Test that the root span is named after the bot's variable, even when
    the bot was created through a container lookup."""
    monkeypatch.setattr(
        "llamabot.recorder.find_or_set_db_path", lambda _: tmp_path / "test.db"
    )

    def create_bot_under_other_name():
        ocr_bot = SimpleBot("test prompt", mock_response="response")
        _ = ocr_bot("test query")
        return ocr_bot

    _ = create_bot_under_other_name()

    spans = get_spans()
    assert len(spans) > 0
    root_names = {s.operation_name for s in spans if s.parent_span_id is None}
    assert "ocr_bot" in root_names

    # A bot reached through a container still records its variable name.
    bot_list = [SimpleBot("test prompt", mock_response="response")]
    bot = bot_list[0]
    _ = bot("test query")

    spans = get_spans()
    root_names = {s.operation_name for s in spans if s.parent_span_id is None}
    # Both bots' root spans are named after their variables, never generically.
    assert {"ocr_bot", "bot"} <= root_names
    assert "simplebot_call" not in root_names


def test_bot_display_spans_empty_database(tmp_path, monkeypatch):
    """Test display_spans() when spans are tracked but not in database."""
    enable_span_recording()
    db_path = tmp_path / "test_spans.db"

    monkeypatch.setattr("llamabot.recorder.find_or_set_db_path", lambda x: db_path)

    bot = SimpleBot(system_prompt="Test prompt", mock_response="Response")

    # Manually add a trace_id that doesn't exist in database
    bot._trace_ids.append("nonexistent-trace-id")

    html = bot.display_spans()

    # SpanList returns "No spans to display" for empty lists
    assert "No spans to display" in html


# Tests for new display methods
def test_generate_config_html_basic():
    """Test that generate_config_html() returns valid HTML."""
    bot = SimpleBot(
        system_prompt="Test prompt",
        model_name="test-model",
        temperature=0.5,
        stream_target="stdout",
    )

    html = bot.generate_config_html()

    # Check that HTML contains expected configuration values
    assert "test-model" in html
    assert "0.5" in html
    assert "stdout" in html
    assert "Test prompt" in html
    assert "SimpleBot Configuration" in html


def test_generate_config_html_flag_and_memory_sections():
    """JSON mode, memory, and completion-kwargs sections render per configuration."""
    bot = SimpleBot(
        system_prompt="Test prompt",
        json_mode=False,
        max_tokens=100,
        top_p=0.9,
    )
    html = bot.generate_config_html()
    assert "No" in html  # JSON Mode off
    assert "None" in html  # no memory
    assert "Additional Parameters" in html
    assert "max_tokens" in html
    assert "100" in html
    assert "top_p" in html
    assert "0.9" in html

    mock_memory = MagicMock()
    json_bot = SimpleBot(
        system_prompt="Test prompt", json_mode=True, memory=mock_memory
    )
    json_html = json_bot.generate_config_html()
    assert "Yes" in json_html  # JSON Mode on
    assert "MagicMock" in json_html  # memory class name

    plain_bot = SimpleBot(system_prompt="Test prompt")
    assert "Additional Parameters" not in plain_bot.generate_config_html()


def test_repr_html_returns_config_not_spans():
    """Test that _repr_html_() returns the configuration HTML, not spans."""
    bot = SimpleBot(system_prompt="Test prompt", model_name="test-model")

    html = bot._repr_html_()

    # Should contain configuration
    assert "SimpleBot Configuration" in html
    assert "test-model" in html
    assert "Test prompt" in html

    # _repr_html_() must delegate to generate_config_html()
    assert html == bot.generate_config_html()
