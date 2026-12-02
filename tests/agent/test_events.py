"""Tests for typed agent-loop events."""

from llamabot.agent.events import (
    AgentEvent,
    AssistantMessage,
    AssistantTextDelta,
    Error,
    ToolCallStart,
    ToolResult,
    TurnEnd,
    TurnStart,
    Usage,
)


def test_event_types_are_agent_event_union_members() -> None:
    """Every phase-1 event class is part of AgentEvent."""
    samples: list[AgentEvent] = [
        TurnStart(model="gpt-4o-mini"),
        AssistantTextDelta(text="hi", step=0),
        AssistantMessage(content="hi", tool_calls=[], step=0),
        ToolCallStart(tool_call_id="c1", name="echo", arguments={}, step=0),
        ToolResult(
            tool_call_id="c1",
            name="echo",
            content="ok",
            is_error=False,
            step=0,
        ),
        Usage(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cost=0.0,
            prompt_tokens_cumulative=1,
            completion_tokens_cumulative=1,
            total_tokens_cumulative=2,
            cost_cumulative=0.0,
            step=0,
        ),
        Error(message="boom", step=0),
        TurnEnd(reason="completed", steps=1, messages=[]),
    ]
    assert len(samples) == 8


def test_turn_end_reasons_are_plain_strings() -> None:
    """TurnEnd.reason is a completed/max_steps/cancelled/error string."""
    for reason in ("completed", "max_steps", "cancelled", "error"):
        event = TurnEnd(reason=reason, steps=0)
        assert event.reason == reason
