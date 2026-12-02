"""Typed events emitted by :class:`~llamabot.agent.loop.Agent`.

Phase 1 of the coding-agent loop streams these dataclasses from
:meth:`~llamabot.agent.loop.Agent.run`. Later phases (JSONL sessions, Typer
CLI / ACP) consume the same types without changing the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union


@dataclass(frozen=True)
class TurnStart:
    """A coding-agent turn has started.

    :param model: LiteLLM model name for this turn.
    """

    model: str


@dataclass(frozen=True)
class AssistantTextDelta:
    """A streamed fragment of assistant text.

    :param text: Incremental text from the provider.
    :param step: Zero-based LLM call index within the turn.
    """

    text: str
    step: int


@dataclass(frozen=True)
class AssistantMessage:
    """An assembled assistant message after an LLM call.

    :param content: Assistant text (empty string when the model only called tools).
    :param tool_calls: LiteLLM-style tool call dictionaries (may be empty).
    :param step: Zero-based LLM call index within the turn.
    """

    content: str
    tool_calls: list[dict[str, Any]]
    step: int


@dataclass(frozen=True)
class ToolCallStart:
    """The loop is about to execute a tool call.

    :param tool_call_id: Provider tool-call id (synthesized if missing).
    :param name: Tool function name.
    :param arguments: Parsed JSON object, or the raw string if parsing failed.
    :param step: Zero-based LLM call index within the turn.
    """

    tool_call_id: str
    name: str
    arguments: Any
    step: int


@dataclass(frozen=True)
class ToolResult:
    """A tool-result message that will be appended to the transcript.

    :param tool_call_id: Matching assistant tool-call id.
    :param name: Tool function name.
    :param content: String content sent back to the model.
    :param is_error: True when this result is an error (exception, bad JSON, unknown name, cancel).
    :param step: Zero-based LLM call index within the turn.
    """

    tool_call_id: str
    name: str
    content: str
    is_error: bool
    step: int


@dataclass(frozen=True)
class Usage:
    """Token usage and estimated cost for one LLM step.

    :param prompt_tokens: Prompt tokens for this step.
    :param completion_tokens: Completion tokens for this step.
    :param total_tokens: Total tokens for this step.
    :param cost: Estimated USD cost for this step from ``litellm.completion_cost``.
    :param prompt_tokens_cumulative: Prompt tokens summed over the turn so far.
    :param completion_tokens_cumulative: Completion tokens summed over the turn so far.
    :param total_tokens_cumulative: Total tokens summed over the turn so far.
    :param cost_cumulative: Estimated USD cost summed over the turn so far.
    :param step: Zero-based LLM call index within the turn.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float
    prompt_tokens_cumulative: int
    completion_tokens_cumulative: int
    total_tokens_cumulative: int
    cost_cumulative: float
    step: int


@dataclass(frozen=True)
class Error:
    """The turn cannot continue.

    Tool-level failures are :class:`ToolResult` events with ``is_error=True``.
    This event is for turn-level stops: max steps, LLM failure after retries.

    :param message: Human-readable explanation.
    :param step: Zero-based LLM call index (the step that failed or the last completed step).
    """

    message: str
    step: int


@dataclass(frozen=True)
class TurnEnd:
    """The turn is finished.

    :param reason: ``completed``, ``max_steps``, ``cancelled``, or ``error``.
    :param steps: Number of LLM calls made during the turn.
    :param messages: Snapshot of the transcript after the turn.
    """

    reason: str
    steps: int
    messages: list[dict[str, Any]] = field(default_factory=list)


AgentEvent = Union[
    TurnStart,
    AssistantTextDelta,
    AssistantMessage,
    ToolCallStart,
    ToolResult,
    Usage,
    Error,
    TurnEnd,
]
