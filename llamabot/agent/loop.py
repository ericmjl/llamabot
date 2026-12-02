"""Async coding-agent loop over a real LiteLLM chat-message transcript.

Phase 1 of :mod:`llamabot.agent`. The loop calls LiteLLM with
``tool_choice="auto"``, runs tool calls from one assistant message concurrently,
feeds tool errors back as tool-result messages, and streams typed events.
``AgentBot`` is not used here.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Sequence

from loguru import logger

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
from llamabot.config import configured_litellm
from llamabot.recorder import Span, get_current_span

TRANSIENT_LLM_ERROR_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "ServiceUnavailableError",
    "Timeout",
}


def tool_function(tool: Callable) -> Callable:
    """Return the callable to invoke for a ``@tool`` object.

    PocketFlow ``FuncNode`` wrappers expose the wrapped function as ``func``.

    :param tool: A ``@tool``-decorated callable or FuncNode.
    :return: The underlying callable.
    """
    func = getattr(tool, "func", None)
    if callable(func):
        return func
    return tool


def tool_function_name(tool: Callable) -> str:
    """Return the tool's function name.

    :param tool: A ``@tool``-decorated callable or FuncNode.
    :return: The name sent to the model as a function name.
    """
    name_attr = getattr(tool, "name", None)
    if isinstance(name_attr, str) and name_attr:
        return name_attr
    func = tool_function(tool)
    return getattr(func, "__name__", getattr(tool, "__name__", "tool"))


def tool_json_schema(tool: Callable) -> dict[str, Any]:
    """Return the LiteLLM tool schema attached by ``@tool``.

    :param tool: A ``@tool``-decorated callable or FuncNode.
    :return: OpenAI-style tool schema dictionary.
    :raises ValueError: If the callable has no ``json_schema``.
    """
    schema = getattr(tool, "json_schema", None)
    if schema is None:
        name = tool_function_name(tool)
        raise ValueError(f"Tool {name} is missing json_schema; decorate it with @tool")
    return schema


def llm_tool_schemas(tools: Sequence[Callable]) -> list[dict[str, Any]]:
    """Build the LiteLLM ``tools`` list from ``@tool`` callables.

    :param tools: Registered tools.
    :return: List of JSON schemas.
    """
    return [tool_json_schema(tool) for tool in tools]


def is_anthropic_model(model: str) -> bool:
    """Return whether ``model`` should get Anthropic prompt-cache breakpoints.

    :param model: LiteLLM model name.
    :return: True for Anthropic Claude models.
    """
    name = model.lower()
    return name.startswith("anthropic/") or "claude" in name


def content_as_cached_blocks(
    content: Any, marker: dict[str, str]
) -> list[dict[str, Any]]:
    """Convert message content to text blocks with ``cache_control`` on the last block.

    :param content: Original message content (string, list, or None).
    :param marker: Cache-control payload, typically ``{"type": "ephemeral"}``.
    :return: Content-block list suitable for LiteLLM Anthropic requests.
    """
    if content is None:
        blocks: list[Any] = [{"type": "text", "text": ""}]
    elif isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        blocks = copy.deepcopy(content)
        if not blocks:
            blocks = [{"type": "text", "text": ""}]
    else:
        blocks = [{"type": "text", "text": str(content)}]
    last = blocks[-1]
    if isinstance(last, dict):
        last = dict(last)
        last["cache_control"] = dict(marker)
        blocks[-1] = last
    return blocks


def with_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy ``messages`` and add Anthropic cache breakpoints.

    Breakpoints go on the first system message and on the latest message.
    The input list is not mutated.

    :param messages: LiteLLM chat messages.
    :return: A deep copy with ``cache_control`` markers.
    """
    copied = copy.deepcopy(messages)
    if not copied:
        return copied
    marker = {"type": "ephemeral"}

    def apply_marker(message: dict[str, Any]) -> None:
        """Attach cache_control to one message's content.

        :param message: Message dictionary to update in place.
        """
        message["content"] = content_as_cached_blocks(message.get("content"), marker)

    for message in copied:
        if message.get("role") == "system":
            apply_marker(message)
            break
    apply_marker(copied[-1])
    return copied


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return whether an LLM exception should be retried.

    :param exc: Exception raised by LiteLLM.
    :return: True for rate limits, timeouts, connection failures, and HTTP 408/429/5xx.
    """
    if type(exc).__name__ in TRANSIENT_LLM_ERROR_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    try:
        status_int = int(status)
    except (TypeError, ValueError):
        return False
    return status_int in {408, 429} or 500 <= status_int < 600


def usage_from_response(response: Any) -> tuple[int, int, int]:
    """Read prompt/completion/total tokens from a LiteLLM response.

    :param response: ``ModelResponse`` or assembled stream object.
    :return: ``(prompt_tokens, completion_tokens, total_tokens)``.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    if isinstance(usage, dict):
        return (
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            int(usage.get("total_tokens") or 0),
        )
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
        int(getattr(usage, "total_tokens", 0) or 0),
    )


def cost_from_response(response: Any, model: str) -> float:
    """Price a completion with ``litellm.completion_cost``.

    :param response: LiteLLM response object.
    :param model: Model name, used when the response does not carry one.
    :return: Estimated USD cost, or ``0.0`` if pricing fails.
    """
    try:
        litellm = configured_litellm()
        cost = litellm.completion_cost(completion_response=response, model=model)
        return float(cost or 0.0)
    except Exception:
        return 0.0


def serialize_tool_output(result: Any) -> str:
    """Serialize a tool return value as a tool-message string.

    :param result: Tool return value.
    :return: String content for a ``role=tool`` message.
    """
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except TypeError:
        return str(result)


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool-call arguments into a JSON object.

    :param raw: Provider argument payload (str, dict, or other).
    :return: ``(args, error)`` — one of the two is None.
    """
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    if not isinstance(raw, str):
        raw = str(raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, "Invalid JSON arguments: expected an object"
    return parsed, None


def tool_call_parts(call: Any, index: int) -> tuple[str, str, Any]:
    """Extract id, name, and arguments from a LiteLLM tool call.

    :param call: Tool-call object or dictionary.
    :param index: Position in the assistant ``tool_calls`` list.
    :return: ``(tool_call_id, name, arguments)``.
    """
    if isinstance(call, dict):
        call_id = call.get("id") or f"call_{index}"
        function = call.get("function") or {}
        name = function.get("name") or call.get("name") or ""
        arguments = function.get("arguments", "{}")
        return str(call_id), str(name), arguments
    call_id = getattr(call, "id", None) or f"call_{index}"
    function = getattr(call, "function", None)
    name = getattr(function, "name", "") if function is not None else ""
    arguments = getattr(function, "arguments", "{}") if function is not None else "{}"
    return str(call_id), str(name), arguments


def tool_calls_as_dicts(tool_calls: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Normalize tool calls to OpenAI-style dictionaries for the transcript.

    :param tool_calls: Provider tool-call objects.
    :return: JSON-serializable tool call list.
    """
    result: list[dict[str, Any]] = []
    for index, call in enumerate(tool_calls or []):
        call_id, name, arguments = tool_call_parts(call, index)
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        result.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return result


def chunk_text_delta(chunk: Any) -> str | None:
    """Extract a text delta from a streamed LiteLLM chunk.

    :param chunk: Stream chunk.
    :return: Incremental text, or None if this chunk has none.
    """
    choices = getattr(chunk, "choices", None)
    if not choices:
        return None
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return None
    if isinstance(delta, dict):
        content = delta.get("content")
    else:
        content = getattr(delta, "content", None)
    if content:
        return str(content)
    return None


def assembled_response_from_deltas(deltas: list[str], usage: Any) -> SimpleNamespace:
    """Build a response-like object when stream assembly is unavailable.

    :param deltas: Collected text deltas.
    :param usage: Optional usage payload from the last chunk.
    :return: Object with ``choices`` and ``usage`` for extract helpers.
    """
    content = "".join(deltas)
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


def assemble_streamed_response(chunks: list[Any], deltas: list[str], usage: Any) -> Any:
    """Assemble streamed chunks into a single response object.

    :param chunks: Raw LiteLLM stream chunks.
    :param deltas: Text deltas already extracted from those chunks.
    :param usage: Usage from the last chunk that carried it.
    :return: ``ModelResponse`` or a SimpleNamespace fallback.
    """
    try:
        from litellm import stream_chunk_builder

        assembled = stream_chunk_builder(chunks)
        if assembled is not None:
            if getattr(assembled, "usage", None) is None and usage is not None:
                assembled.usage = usage
            return assembled
    except Exception:
        logger.debug("stream_chunk_builder failed; falling back to concatenated deltas")
    return assembled_response_from_deltas(deltas, usage)


async def await_or_cancel(awaitable: Any, cancel_event: asyncio.Event | None) -> Any:
    """Await ``awaitable``, aborting if ``cancel_event`` is set.

    :param awaitable: Coroutine or Future.
    :param cancel_event: Optional cooperative cancel signal.
    :return: The awaitable's result.
    :raises asyncio.CancelledError: If the event is set or the task is cancelled.
    """
    if cancel_event is None:
        return await awaitable
    if cancel_event.is_set():
        raise asyncio.CancelledError()
    task = asyncio.ensure_future(awaitable)
    watcher = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {task, watcher}, return_when=asyncio.FIRST_COMPLETED
        )
        if watcher in done and cancel_event.is_set():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
            raise asyncio.CancelledError()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        return await task
    except asyncio.CancelledError:
        task.cancel()
        watcher.cancel()
        with contextlib.suppress(BaseException):
            await task
        with contextlib.suppress(BaseException):
            await watcher
        raise


async def invoke_tool(func: Callable, arguments: dict[str, Any]) -> Any:
    """Call a tool, awaiting coroutines and running sync functions in a thread.

    :param func: Tool callable.
    :param arguments: Keyword arguments from the model.
    :return: The tool's return value.
    """
    unwrapped = inspect.unwrap(func)
    if inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(unwrapped):
        return await func(**arguments)
    return await asyncio.to_thread(func, **arguments)


class Agent:
    """Async coding-agent loop over LiteLLM chat messages.

    :param model: LiteLLM model name.
    :param tools: ``@tool``-decorated callables. Empty means text-only turns.
    :param system_prompt: Inserted as the first system message when the
        transcript has none.
    :param messages: Optional existing LiteLLM transcript.
    :param max_steps: Maximum LLM calls per :meth:`run`.
    :param max_retries: Additional LiteLLM attempts after a transient error.
    :param retry_backoff_start: Initial backoff seconds (doubled each retry).
    :param temperature: Sampling temperature.
    :param stream: Whether to request a streamed completion.
    :param transform_messages: Optional hook applied before each LLM call
        (compaction seam for phase 3). Must not be required to mutate
        :attr:`messages`.
    :param completion_kwargs: Extra kwargs forwarded to ``litellm.acompletion``.
    """

    def __init__(
        self,
        model: str,
        tools: Sequence[Callable] | None = None,
        system_prompt: str = "",
        messages: list[dict[str, Any]] | None = None,
        max_steps: int = 20,
        max_retries: int = 3,
        retry_backoff_start: float = 0.5,
        temperature: float = 0.0,
        stream: bool = True,
        transform_messages: (
            Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None
        ) = None,
        **completion_kwargs: Any,
    ) -> None:
        self.model = model
        self.tools = list(tools or [])
        for tool in self.tools:
            tool_json_schema(tool)
        self.tool_map = {tool_function_name(tool): tool for tool in self.tools}
        self.system_prompt = system_prompt
        self.messages: list[dict[str, Any]] = list(messages or [])
        if system_prompt and not any(
            message.get("role") == "system" for message in self.messages
        ):
            self.messages.insert(0, {"role": "system", "content": system_prompt})
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.retry_backoff_start = retry_backoff_start
        self.temperature = temperature
        self.stream = stream
        self.transform_messages = transform_messages
        self.completion_kwargs = completion_kwargs
        self.prompt_tokens_cumulative = 0
        self.completion_tokens_cumulative = 0
        self.total_tokens_cumulative = 0
        self.cost_cumulative = 0.0

    def messages_for_llm(self) -> list[dict[str, Any]]:
        """Build the outgoing message list for one LiteLLM call.

        Applies :attr:`transform_messages` and Anthropic cache breakpoints
        to a copy. :attr:`messages` is left unchanged.

        :return: Messages to send to the provider.
        """
        messages = list(self.messages)
        if self.transform_messages is not None:
            messages = self.transform_messages(messages)
        if is_anthropic_model(self.model):
            messages = with_cache_control(messages)
        return messages

    def completion_kwargs_for_turn(
        self, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Build ``litellm.acompletion`` kwargs for one step.

        :param messages: Outgoing chat messages.
        :return: Keyword arguments including ``tool_choice="auto"``.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": self.stream,
            "tool_choice": "auto",
        }
        kwargs.update(self.completion_kwargs)
        if self.tools:
            kwargs["tools"] = llm_tool_schemas(self.tools)
        if self.stream:
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def record_usage(self, response: Any) -> Usage:
        """Accumulate usage/cost from one response and return the event.

        :param response: LiteLLM response for this step.
        :return: :class:`~llamabot.agent.events.Usage` event (step filled by caller).
        """
        prompt_tokens, completion_tokens, total_tokens = usage_from_response(response)
        cost = cost_from_response(response, self.model)
        self.prompt_tokens_cumulative += prompt_tokens
        self.completion_tokens_cumulative += completion_tokens
        self.total_tokens_cumulative += total_tokens
        self.cost_cumulative += cost
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            prompt_tokens_cumulative=self.prompt_tokens_cumulative,
            completion_tokens_cumulative=self.completion_tokens_cumulative,
            total_tokens_cumulative=self.total_tokens_cumulative,
            cost_cumulative=self.cost_cumulative,
            step=0,
        )

    def reset_usage(self) -> None:
        """Clear cumulative usage counters for a new turn."""
        self.prompt_tokens_cumulative = 0
        self.completion_tokens_cumulative = 0
        self.total_tokens_cumulative = 0
        self.cost_cumulative = 0.0

    def append_assistant_message(
        self, content: str, call_dicts: list[dict[str, Any]]
    ) -> None:
        """Append an assistant row to the transcript.

        :param content: Assistant text.
        :param call_dicts: Normalized tool calls (possibly empty).
        """
        row: dict[str, Any] = {"role": "assistant", "content": content}
        if call_dicts:
            row["tool_calls"] = call_dicts
            if not content:
                row["content"] = None
        self.messages.append(row)

    def append_tool_message(self, result: ToolResult) -> None:
        """Append a tool-result row matching ``result.tool_call_id``.

        :param result: Tool result event to persist.
        """
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": result.tool_call_id,
                "content": result.content,
            }
        )

    async def call_llm(
        self, messages: list[dict[str, Any]], cancel_event: asyncio.Event | None
    ) -> Any:
        """Call LiteLLM with retries for transient errors.

        :param messages: Outgoing messages.
        :param cancel_event: Optional cooperative cancel signal.
        :return: Raw ``acompletion`` result (``ModelResponse`` or stream).
        """
        litellm = configured_litellm()
        kwargs = self.completion_kwargs_for_turn(messages)
        delay = self.retry_backoff_start
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError()
            try:
                result = litellm.acompletion(**kwargs)
                if inspect.iscoroutine(result):
                    return await await_or_cancel(result, cancel_event)
                return result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if not is_transient_llm_error(exc) or attempt >= self.max_retries:
                    raise
                logger.warning(
                    "Transient LLM error on attempt {}: {}", attempt + 1, exc
                )
                await asyncio.sleep(delay)
                delay *= 2
        assert last_exc is not None
        raise last_exc

    async def consume_llm_response(
        self, response: Any, cancel_event: asyncio.Event | None
    ) -> tuple[list[str], Any]:
        """Consume a LiteLLM response or stream into deltas plus a final object.

        :param response: ``ModelResponse`` or async stream.
        :param cancel_event: Optional cooperative cancel signal.
        :return: ``(text_deltas, assembled_response)``.
        """
        is_stream = inspect.isasyncgen(response) or (
            hasattr(response, "__aiter__")
            and getattr(response, "choices", None) is None
        )
        if is_stream:
            chunks: list[Any] = []
            deltas: list[str] = []
            usage: Any = None
            async for chunk in response:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError()
                chunks.append(chunk)
                text = chunk_text_delta(chunk)
                if text:
                    deltas.append(text)
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage:
                    usage = chunk_usage
            return deltas, assemble_streamed_response(chunks, deltas, usage)
        return [], response

    async def run_one_tool(
        self, call_id: str, name: str, raw_arguments: Any, step: int
    ) -> ToolResult:
        """Execute one tool call or synthesize an error tool result.

        :param call_id: Provider tool-call id.
        :param name: Tool name.
        :param raw_arguments: Raw argument payload from the model.
        :param step: Current LLM step index.
        :return: Tool result event (possibly ``is_error=True``).
        """
        args, parse_error = parse_tool_arguments(raw_arguments)
        if parse_error is not None:
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content=parse_error,
                is_error=True,
                step=step,
            )
        if name not in self.tool_map:
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content=f"Unknown tool: {name}",
                is_error=True,
                step=step,
            )
        try:
            func = tool_function(self.tool_map[name])
            output = await invoke_tool(func, args or {})
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content=serialize_tool_output(output),
                is_error=False,
                step=step,
            )
        except asyncio.CancelledError:
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content="Tool cancelled",
                is_error=True,
                step=step,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content=f"{type(exc).__name__}: {exc}",
                is_error=True,
                step=step,
            )

    async def run_tool_batch(
        self,
        call_dicts: list[dict[str, Any]],
        step: int,
        cancel_event: asyncio.Event | None,
    ) -> AsyncIterator[AgentEvent]:
        """Run all tool calls from one assistant message concurrently.

        Results are appended in assistant source order. If the batch is
        cancelled, every ``tool_call_id`` still gets a tool message.

        :param call_dicts: Normalized tool calls.
        :param step: Current LLM step index.
        :param cancel_event: Optional cooperative cancel signal.
        :return: Async iterator of start/result events.
        """
        parsed: list[tuple[str, str, Any]] = []
        for index, call in enumerate(call_dicts):
            call_id, name, raw_arguments = tool_call_parts(call, index)
            args, parse_error = parse_tool_arguments(raw_arguments)
            display_args: Any = (
                args if parse_error is None and args is not None else raw_arguments
            )
            yield ToolCallStart(
                tool_call_id=call_id,
                name=name,
                arguments=display_args,
                step=step,
            )
            parsed.append((call_id, name, raw_arguments))

        tasks = [
            asyncio.create_task(self.run_one_tool(call_id, name, raw_arguments, step))
            for call_id, name, raw_arguments in parsed
        ]
        cancelled = False
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError()
            results = await await_or_cancel(asyncio.gather(*tasks), cancel_event)
        except asyncio.CancelledError:
            cancelled = True
            for task in tasks:
                task.cancel()
            results = []
            for (call_id, name, _raw), task in zip(parsed, tasks):
                if task.done() and not task.cancelled() and task.exception() is None:
                    results.append(task.result())
                else:
                    results.append(
                        ToolResult(
                            tool_call_id=call_id,
                            name=name,
                            content="Tool cancelled",
                            is_error=True,
                            step=step,
                        )
                    )
        for result in results:
            self.append_tool_message(result)
            yield result
        if cancelled:
            raise asyncio.CancelledError()

    async def run(
        self,
        user_message: str | None = None,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run one turn until a plain-text assistant reply, limit, or cancel.

        :param user_message: Optional user text to append before the first LLM call.
        :param cancel_event: Cooperative abort signal for the running turn.
        :return: Async iterator of typed events, ending with :class:`TurnEnd`.
        """
        from llamabot.bot.simplebot import extract_content, extract_tool_calls

        self.reset_usage()
        yield TurnStart(model=self.model)
        if user_message is not None:
            self.messages.append({"role": "user", "content": user_message})

        reason = "completed"
        steps = 0
        current_span = get_current_span()
        if current_span:
            turn_span = current_span.span("agent_turn", model=self.model)
        else:
            turn_span = Span("agent_turn", model=self.model)

        try:
            with turn_span:
                for step in range(self.max_steps):
                    if cancel_event is not None and cancel_event.is_set():
                        reason = "cancelled"
                        break
                    steps = step + 1
                    outgoing = self.messages_for_llm()
                    try:
                        raw_response = await self.call_llm(outgoing, cancel_event)
                        deltas, response = await self.consume_llm_response(
                            raw_response, cancel_event
                        )
                    except asyncio.CancelledError:
                        reason = "cancelled"
                        raise
                    except Exception as exc:
                        reason = "error"
                        yield Error(message=str(exc), step=step)
                        break

                    for delta in deltas:
                        yield AssistantTextDelta(text=delta, step=step)

                    content = extract_content(response) or ""
                    call_dicts = tool_calls_as_dicts(extract_tool_calls(response))
                    yield AssistantMessage(
                        content=content, tool_calls=call_dicts, step=step
                    )
                    self.append_assistant_message(content, call_dicts)

                    usage_event = self.record_usage(response)
                    yield Usage(
                        prompt_tokens=usage_event.prompt_tokens,
                        completion_tokens=usage_event.completion_tokens,
                        total_tokens=usage_event.total_tokens,
                        cost=usage_event.cost,
                        prompt_tokens_cumulative=usage_event.prompt_tokens_cumulative,
                        completion_tokens_cumulative=(
                            usage_event.completion_tokens_cumulative
                        ),
                        total_tokens_cumulative=usage_event.total_tokens_cumulative,
                        cost_cumulative=usage_event.cost_cumulative,
                        step=step,
                    )

                    if not call_dicts:
                        reason = "completed"
                        break

                    try:
                        async for event in self.run_tool_batch(
                            call_dicts, step, cancel_event
                        ):
                            yield event
                    except asyncio.CancelledError:
                        reason = "cancelled"
                        raise
                else:
                    reason = "max_steps"
                    yield Error(
                        message=f"Exceeded max_steps={self.max_steps}",
                        step=max(steps - 1, 0),
                    )
        except asyncio.CancelledError:
            reason = "cancelled"
            yield TurnEnd(reason=reason, steps=steps, messages=list(self.messages))
            if cancel_event is not None and cancel_event.is_set():
                return
            raise

        yield TurnEnd(reason=reason, steps=steps, messages=list(self.messages))
