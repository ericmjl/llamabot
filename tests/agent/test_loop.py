"""Tests for the phase-1 ``llamabot.agent`` loop.

LiteLLM is mocked; these tests never open a network connection.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from typing import Any, AsyncIterator
from unittest.mock import MagicMock

import pytest
from litellm import ModelResponse

from llamabot.agent.events import (
    AssistantMessage,
    AssistantTextDelta,
    Error,
    ToolCallStart,
    ToolResult,
    TurnEnd,
    TurnStart,
    Usage,
)
from llamabot.agent.loop import (
    Agent,
    cost_from_response,
    is_anthropic_model,
    is_transient_llm_error,
    usage_from_response,
    with_cache_control,
)
from llamabot.components.tools import tool


def completion_message(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
) -> ModelResponse:
    """Build a LiteLLM ``ModelResponse`` for mocked ``acompletion``.

    :param content: Assistant text.
    :param tool_calls: Optional OpenAI-style tool call dicts.
    :param usage: Optional usage dict.
    :return: A ``ModelResponse``.
    """
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    usage_payload = usage or {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }
    return ModelResponse(
        id="mock",
        choices=[
            {
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        created=0,
        model="mock",
        object="chat.completion",
        usage=usage_payload,
    )


def function_tool_call(
    name: str, arguments: Any, call_id: str = "call_1"
) -> dict[str, Any]:
    """OpenAI-style tool call dict.

    :param name: Tool name.
    :param arguments: JSON string or object for ``function.arguments``.
    :param call_id: Tool call id.
    :return: Tool call dictionary.
    """
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


@tool
def echo(text: str) -> str:
    """Echo text back.

    :param text: Value to echo.
    :return: The same text.
    """
    return text


@tool
def boom(text: str) -> str:
    """Raise an error.

    :param text: Ignored.
    :return: Never returns.
    """
    raise RuntimeError(f"tool exploded: {text}")


class FakeLiteLLM:
    """Stand-in for the module returned by ``configured_litellm``."""

    def __init__(
        self,
        responses: list[Any] | None = None,
        cost: float = 0.01,
        acompletion: Any = None,
    ) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.cost = cost
        if acompletion is not None:
            self.acompletion = acompletion

    async def acompletion(self, **kwargs: Any) -> Any:
        """Return the next queued response.

        :param kwargs: LiteLLM completion kwargs.
        :return: A ``ModelResponse`` or async stream.
        """
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected acompletion call")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item) and not isinstance(item, ModelResponse):
            result = item()
            if asyncio.iscoroutine(result):
                return await result
            return result
        return item

    def completion_cost(self, **kwargs: Any) -> float:
        """Return a fixed cost.

        :param kwargs: LiteLLM cost kwargs.
        :return: Fake USD cost.
        """
        return self.cost


def patch_litellm(monkeypatch: pytest.MonkeyPatch, fake: FakeLiteLLM) -> FakeLiteLLM:
    """Point the agent loop at ``fake``.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param fake: Fake LiteLLM module.
    :return: The same fake, for assertions.
    """
    monkeypatch.setattr(
        "llamabot.agent.loop.configured_litellm", lambda: fake, raising=True
    )
    return fake


async def collect(agent: Agent, user_message: str | None = None, **kwargs: Any) -> list:
    """Collect all events from ``agent.run``.

    :param agent: Agent under test.
    :param user_message: Optional user prompt.
    :param kwargs: Extra ``run`` kwargs.
    :return: Event list.
    """
    return [event async for event in agent.run(user_message, **kwargs)]


# @spec AGEN-LOOP-001, AGEN-LOOP-002, AGEN-LOOP-003, AGEN-LOOP-011
@pytest.mark.asyncio
async def test_plain_text_assistant_ends_turn_with_real_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A text reply with no tool calls ends the turn; history is LiteLLM dicts."""
    fake = patch_litellm(
        monkeypatch,
        FakeLiteLLM([completion_message("hello there")]),
    )
    agent = Agent(
        model="gpt-4o-mini",
        tools=[echo],
        system_prompt="You are terse.",
        stream=False,
        retry_backoff_start=0.0,
    )
    events = await collect(agent, "hi")

    assert isinstance(events[0], TurnStart)
    assert events[0].model == "gpt-4o-mini"
    messages = [e for e in events if isinstance(e, AssistantMessage)]
    assert messages[0].content == "hello there"
    assert messages[0].tool_calls == []
    assert any(isinstance(e, Usage) for e in events)
    end = events[-1]
    assert isinstance(end, TurnEnd)
    assert end.reason == "completed"
    assert end.steps == 1

    roles = [m["role"] for m in agent.messages]
    assert roles == ["system", "user", "assistant"]
    assert agent.messages[0]["content"] == "You are terse."
    assert agent.messages[1]["content"] == "hi"
    assert agent.messages[2]["content"] == "hello there"
    assert "tool_calls" not in agent.messages[2] or not agent.messages[2].get(
        "tool_calls"
    )
    assert fake.calls[0]["tool_choice"] == "auto"
    assert fake.calls[0]["tools"] == [echo.json_schema]


# @spec AGEN-LOOP-010
@pytest.mark.asyncio
async def test_llm_is_called_with_tool_choice_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM receives tool_choice auto and @tool JSON schemas."""
    fake = patch_litellm(monkeypatch, FakeLiteLLM([completion_message("done")]))
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False)
    await collect(agent, "go")
    assert fake.calls[0]["tool_choice"] == "auto"
    assert fake.calls[0]["tools"][0]["function"]["name"] == "echo"


# @spec AGEN-LOOP-020
@pytest.mark.asyncio
async def test_parallel_tool_calls_run_concurrently_and_append_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple tool calls from one assistant message run at the same time."""
    barrier = threading.Barrier(2, timeout=2)
    max_running = {"n": 0}
    running = {"n": 0}
    lock = threading.Lock()

    @tool
    def ping_a() -> str:
        """Ping a.

        :return: Letter a.
        """
        with lock:
            running["n"] += 1
            max_running["n"] = max(max_running["n"], running["n"])
        barrier.wait()
        with lock:
            running["n"] -= 1
        return "a"

    @tool
    def ping_b() -> str:
        """Ping b.

        :return: Letter b.
        """
        with lock:
            running["n"] += 1
            max_running["n"] = max(max_running["n"], running["n"])
        barrier.wait()
        with lock:
            running["n"] -= 1
        return "b"

    fake = patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[
                        function_tool_call("ping_a", {}, "call_a"),
                        function_tool_call("ping_b", {}, "call_b"),
                    ],
                ),
                completion_message("both done"),
            ]
        ),
    )
    agent = Agent(
        model="gpt-4o-mini",
        tools=[ping_a, ping_b],
        stream=False,
        retry_backoff_start=0.0,
    )
    events = await collect(agent, "ping both")

    assert max_running["n"] == 2
    tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_a", "call_b"]
    assert [m["content"] for m in tool_msgs] == ["a", "b"]
    starts = [e for e in events if isinstance(e, ToolCallStart)]
    results = [e for e in events if isinstance(e, ToolResult)]
    assert [s.name for s in starts] == ["ping_a", "ping_b"]
    assert [r.content for r in results] == ["a", "b"]
    assert all(not r.is_error for r in results)
    assert fake.calls[1]["messages"][-2]["role"] == "tool"
    assert fake.calls[1]["messages"][-1]["role"] == "tool"


# @spec AGEN-LOOP-021
@pytest.mark.asyncio
async def test_tool_exception_becomes_tool_result_and_loop_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool exceptions are tool-result errors; the model gets another turn."""
    patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[function_tool_call("boom", {"text": "x"}, "call_x")],
                ),
                completion_message("I saw the error"),
            ]
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[boom], stream=False)
    events = await collect(agent, "explode")
    results = [e for e in events if isinstance(e, ToolResult)]
    assert results[0].is_error
    assert "RuntimeError" in results[0].content
    assert events[-1].reason == "completed"
    tool_msg = [m for m in agent.messages if m["role"] == "tool"][0]
    assert tool_msg["tool_call_id"] == "call_x"


# @spec AGEN-LOOP-022
@pytest.mark.asyncio
async def test_invalid_json_arguments_become_tool_result_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bad JSON arguments are reported as a tool error; the loop continues."""
    patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[
                        function_tool_call("echo", "{not-json", "call_bad"),
                    ],
                ),
                completion_message("ok"),
            ]
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False)
    events = await collect(agent, "bad args")
    results = [e for e in events if isinstance(e, ToolResult)]
    assert results[0].is_error
    assert "JSON" in results[0].content
    assert events[-1].reason == "completed"


# @spec AGEN-LOOP-023
@pytest.mark.asyncio
async def test_unknown_tool_name_becomes_tool_result_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown tool names are reported as a tool error; the loop continues."""
    patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[
                        function_tool_call("not_a_tool", {}, "call_missing"),
                    ],
                ),
                completion_message("ok"),
            ]
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False)
    events = await collect(agent, "missing")
    results = [e for e in events if isinstance(e, ToolResult)]
    assert results[0].is_error
    assert "unknown" in results[0].content.lower()
    assert events[-1].reason == "completed"


# @spec AGEN-LOOP-024
@pytest.mark.asyncio
async def test_max_steps_stops_after_configured_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop stops after max_steps LLM calls even if tools remain."""
    patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[function_tool_call("echo", {"text": "1"}, "c1")],
                ),
                completion_message(
                    None,
                    tool_calls=[function_tool_call("echo", {"text": "2"}, "c2")],
                ),
                completion_message("should not be requested"),
            ]
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[echo], max_steps=2, stream=False)
    events = await collect(agent, "loop")
    errors = [e for e in events if isinstance(e, Error)]
    assert errors
    assert events[-1].reason == "max_steps"
    assert events[-1].steps == 2
    assert sum(1 for m in agent.messages if m["role"] == "assistant") == 2


# @spec AGEN-LOOP-030
@pytest.mark.asyncio
async def test_retries_transient_llm_errors_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate-limit errors retry with backoff and then succeed."""

    class RateLimitError(Exception):
        """Transient provider error."""

        status_code = 429

    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr("llamabot.agent.loop.asyncio.sleep", fake_sleep)
    fake = patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                RateLimitError("slow down"),
                RateLimitError("still slow"),
                completion_message("recovered"),
            ]
        ),
    )
    agent = Agent(
        model="gpt-4o-mini",
        tools=[echo],
        stream=False,
        max_retries=3,
        retry_backoff_start=0.5,
    )
    events = await collect(agent, "retry me")
    assert events[-1].reason == "completed"
    assert any(
        isinstance(e, AssistantMessage) and e.content == "recovered" for e in events
    )
    assert len(fake.calls) == 3
    assert sleep_calls == [0.5, 1.0]


# @spec AGEN-LOOP-030
@pytest.mark.asyncio
async def test_exhausted_retries_on_transient_error_end_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A still-failing rate limit after max_retries ends the turn with Error."""

    class RateLimitError(Exception):
        """Transient provider error that never recovers."""

        status_code = 429

    async def fake_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr("llamabot.agent.loop.asyncio.sleep", fake_sleep)
    patch_litellm(
        monkeypatch,
        FakeLiteLLM([RateLimitError("slow"), RateLimitError("still slow")]),
    )
    agent = Agent(
        model="gpt-4o-mini",
        tools=[echo],
        stream=False,
        max_retries=1,
        retry_backoff_start=0.0,
    )
    events = await collect(agent, "never recovers")
    assert any(isinstance(e, Error) for e in events)
    assert events[-1].reason == "error"


# @spec AGEN-LOOP-030
@pytest.mark.asyncio
async def test_non_transient_llm_error_ends_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 400-class LLM error is not retried and ends the turn with Error."""

    class BadRequestError(Exception):
        """Non-transient provider error."""

        status_code = 400

    patch_litellm(monkeypatch, FakeLiteLLM([BadRequestError("nope")]))
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False, max_retries=3)
    events = await collect(agent, "fail")
    assert any(isinstance(e, Error) for e in events)
    assert events[-1].reason == "error"
    assert all(m["role"] != "assistant" for m in agent.messages)


# @spec AGEN-LOOP-031
@pytest.mark.asyncio
async def test_usage_is_summed_and_priced_with_completion_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Usage events sum response.usage and litellm.completion_cost per turn."""
    fake = patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[function_tool_call("echo", {"text": "z"}, "c1")],
                    usage={
                        "prompt_tokens": 10,
                        "completion_tokens": 4,
                        "total_tokens": 14,
                    },
                ),
                completion_message(
                    "done",
                    usage={
                        "prompt_tokens": 20,
                        "completion_tokens": 6,
                        "total_tokens": 26,
                    },
                ),
            ],
            cost=0.02,
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False)
    events = await collect(agent, "cost")
    usages = [e for e in events if isinstance(e, Usage)]
    assert len(usages) == 2
    assert usages[0].prompt_tokens == 10
    assert usages[0].cost == 0.02
    assert usages[1].prompt_tokens_cumulative == 30
    assert usages[1].completion_tokens_cumulative == 10
    assert usages[1].total_tokens_cumulative == 40
    assert usages[1].cost_cumulative == pytest.approx(0.04)
    assert fake.calls  # completion_cost is exercised via configured_litellm


# @spec AGEN-LOOP-032
@pytest.mark.asyncio
async def test_anthropic_requests_get_cache_control_on_system_and_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic models add cache_control on system and latest outgoing messages."""
    fake = patch_litellm(monkeypatch, FakeLiteLLM([completion_message("cached")]))
    agent = Agent(
        model="anthropic/claude-sonnet-4-5",
        tools=[echo],
        system_prompt="sys",
        stream=False,
    )
    await collect(agent, "user text")
    outgoing = fake.calls[0]["messages"]
    assert outgoing[0]["role"] == "system"
    system_content = outgoing[0]["content"]
    assert isinstance(system_content, list)
    assert system_content[0]["cache_control"] == {"type": "ephemeral"}
    last = outgoing[-1]
    last_content = last["content"]
    assert isinstance(last_content, list)
    assert last_content[-1]["cache_control"] == {"type": "ephemeral"}
    # Stored history is not rewritten with cache_control blocks.
    assert isinstance(agent.messages[0]["content"], str)


@pytest.mark.asyncio
async def test_openai_requests_do_not_add_cache_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-Anthropic models keep plain string content on the wire."""
    fake = patch_litellm(monkeypatch, FakeLiteLLM([completion_message("ok")]))
    agent = Agent(model="gpt-4o-mini", system_prompt="sys", stream=False)
    await collect(agent, "hi")
    outgoing = fake.calls[0]["messages"]
    assert isinstance(outgoing[0]["content"], str)
    assert isinstance(outgoing[-1]["content"], str)


# @spec AGEN-LOOP-012
@pytest.mark.asyncio
async def test_transform_messages_hook_is_applied_to_outgoing_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transform_messages is the phase-3 compaction seam."""
    fake = patch_litellm(monkeypatch, FakeLiteLLM([completion_message("ok")]))

    def drop_user(messages: list[dict]) -> list[dict]:
        return [m for m in messages if m["role"] != "user"]

    agent = Agent(
        model="gpt-4o-mini",
        system_prompt="sys",
        stream=False,
        transform_messages=drop_user,
    )
    await collect(agent, "secret")
    roles = [m["role"] for m in fake.calls[0]["messages"]]
    assert "user" not in roles
    assert any(m["role"] == "user" for m in agent.messages)


# @spec AGEN-LOOP-040, AGEN-LOOP-041
@pytest.mark.asyncio
async def test_streaming_emits_text_deltas_then_assistant_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed LiteLLM chunks become AssistantTextDelta events."""

    class Delta:
        def __init__(self, content: str | None) -> None:
            self.content = content
            self.tool_calls = None

    class Choice:
        def __init__(self, content: str | None) -> None:
            self.delta = Delta(content)

    class Chunk:
        def __init__(self, content: str | None, usage: dict | None = None) -> None:
            self.choices = [Choice(content)]
            self.usage = usage

    async def acompletion(**kwargs: Any) -> AsyncIterator[Chunk]:
        async def chunks() -> AsyncIterator[Chunk]:
            yield Chunk("Hel")
            yield Chunk("lo")
            yield Chunk(
                None,
                usage={
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            )

        return chunks()

    fake = FakeLiteLLM(cost=0.0, acompletion=acompletion)
    patch_litellm(monkeypatch, fake)
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=True)
    events = await collect(agent, "stream")
    deltas = [e for e in events if isinstance(e, AssistantTextDelta)]
    assert [d.text for d in deltas] == ["Hel", "lo"]
    messages = [e for e in events if isinstance(e, AssistantMessage)]
    assert messages[0].content == "Hello"
    assert events[-1].reason == "completed"


# @spec AGEN-LOOP-042
@pytest.mark.asyncio
async def test_cancel_event_stops_turn_and_keeps_history_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cancel_event aborts a running LLM call without a partial assistant row."""
    cancel = asyncio.Event()

    async def hang(**kwargs: Any) -> ModelResponse:
        cancel.set()
        await asyncio.sleep(30)
        return completion_message("late")

    patch_litellm(monkeypatch, FakeLiteLLM(acompletion=hang))
    agent = Agent(model="gpt-4o-mini", tools=[echo], stream=False)
    events = await collect(agent, "wait", cancel_event=cancel)
    assert events[-1].reason == "cancelled"
    assert all(m["role"] != "assistant" for m in agent.messages)


# @spec AGEN-LOOP-042
@pytest.mark.asyncio
async def test_task_cancel_during_tools_writes_matching_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling during tool execution still pairs every tool_call_id."""
    started = threading.Event()

    @tool
    def hang() -> str:
        """Block until the test cancels.

        :return: A string if not cancelled.
        """
        started.set()
        threading.Event().wait(timeout=0.05)
        return "should-not-finish"

    patch_litellm(
        monkeypatch,
        FakeLiteLLM(
            [
                completion_message(
                    None,
                    tool_calls=[
                        function_tool_call("hang", {}, "call_hang"),
                        function_tool_call("echo", {"text": "ok"}, "call_echo"),
                    ],
                )
            ]
        ),
    )
    agent = Agent(model="gpt-4o-mini", tools=[hang, echo], stream=False)

    async def runner() -> list:
        return await collect(agent, "hang please")

    task = asyncio.create_task(runner())
    await asyncio.to_thread(started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assistant = [m for m in agent.messages if m["role"] == "assistant"]
    assert assistant
    tool_ids = [m["tool_call_id"] for m in agent.messages if m["role"] == "tool"]
    call_ids = [tc["id"] for tc in assistant[0]["tool_calls"]]
    assert sorted(tool_ids) == sorted(call_ids)


def test_is_anthropic_model_detects_claude_names() -> None:
    """Anthropic detection covers provider prefix and claude substrings."""
    assert is_anthropic_model("anthropic/claude-sonnet-4-5")
    assert is_anthropic_model("claude-3-5-sonnet")
    assert not is_anthropic_model("gpt-4o-mini")
    assert not is_anthropic_model("ollama_chat/llama3.1")


def test_with_cache_control_marks_system_and_last_message() -> None:
    """Cache breakpoints land on the system prompt and the latest message."""
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    marked = with_cache_control(messages)
    assert marked[0]["content"][0]["cache_control"]["type"] == "ephemeral"
    assert marked[-1]["content"][0]["cache_control"]["type"] == "ephemeral"
    assert messages[0]["content"] == "sys"


def test_is_transient_llm_error_by_status_and_name() -> None:
    """Rate limits, timeouts, and 5xx are retryable; 4xx are not."""

    class RateLimitError(Exception):
        """Named like LiteLLM's rate-limit class."""

    class Timeout(Exception):
        """Named like LiteLLM's timeout class."""

    class ClientError(Exception):
        """A 400-class failure."""

        status_code = 400

    class ServerError(Exception):
        """A 503 failure."""

        status_code = 503

    assert is_transient_llm_error(RateLimitError())
    assert is_transient_llm_error(Timeout())
    assert is_transient_llm_error(ServerError())
    assert not is_transient_llm_error(ClientError())
    assert not is_transient_llm_error(ValueError("nope"))


def test_usage_from_response_reads_object_or_dict() -> None:
    """usage_from_response accepts dict and attribute usage payloads."""
    response = MagicMock()
    response.usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    assert usage_from_response(response) == (1, 2, 3)
    response.usage = MagicMock(prompt_tokens=4, completion_tokens=5, total_tokens=9)
    assert usage_from_response(response) == (4, 5, 9)
    response.usage = None
    assert usage_from_response(response) == (0, 0, 0)


def test_cost_from_response_returns_zero_when_pricing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion_cost failure does not abort the turn."""

    class Broken:
        def completion_cost(self, **kwargs: Any) -> float:
            raise ValueError("no price")

    monkeypatch.setattr("llamabot.agent.loop.configured_litellm", lambda: Broken())
    assert cost_from_response(MagicMock(), "gpt-4o-mini") == 0.0


def test_agent_requires_json_schema_on_tools() -> None:
    """Tools must be @tool-decorated so schemas exist."""

    def bare(text: str) -> str:
        return text

    with pytest.raises(ValueError, match="json_schema"):
        Agent(model="gpt-4o-mini", tools=[bare])


def test_helper_edge_cases_for_messages_args_and_chunks() -> None:
    """Public helpers cover empty, non-string, and object payloads."""
    from llamabot.agent.loop import (
        chunk_text_delta,
        content_as_cached_blocks,
        parse_tool_arguments,
        serialize_tool_output,
        tool_call_parts,
        tool_calls_as_dicts,
    )

    assert with_cache_control([]) == []
    marker = {"type": "ephemeral"}
    assert content_as_cached_blocks(None, marker)[0]["text"] == ""
    assert content_as_cached_blocks([], marker)[0]["text"] == ""
    assert (
        content_as_cached_blocks([{"type": "text", "text": "x"}], marker)[-1][
            "cache_control"
        ]
        == marker
    )
    assert content_as_cached_blocks(12, marker)[0]["text"] == "12"
    assert parse_tool_arguments({"a": 1}) == ({"a": 1}, None)
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments(None) == ({}, None)
    assert parse_tool_arguments("[1]")[0] is None
    assert serialize_tool_output({"k": 1}) == '{"k": 1}'
    obj = SimpleNamespace(
        id=None,
        function=SimpleNamespace(name="echo", arguments={"text": "z"}),
    )
    call_id, name, parsed_arguments = tool_call_parts(obj, 3)
    assert call_id == "call_3"
    assert name == "echo"
    assert parsed_arguments == {"text": "z"}
    dicts = tool_calls_as_dicts([obj])
    assert dicts[0]["function"]["name"] == "echo"
    assert json.loads(dicts[0]["function"]["arguments"]) == {"text": "z"}
    empty = SimpleNamespace(choices=None)
    assert chunk_text_delta(empty) is None
    no_delta = SimpleNamespace(choices=[SimpleNamespace(delta=None)])
    assert chunk_text_delta(no_delta) is None
    dict_delta = SimpleNamespace(choices=[SimpleNamespace(delta={"content": "x"})])
    assert chunk_text_delta(dict_delta) == "x"
