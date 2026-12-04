"""Class definition for SimpleBot and :class:`AsyncSimpleBot`."""

from __future__ import annotations

import contextvars
import json
import uuid
from types import NoneType
from typing import (
    TYPE_CHECKING,
    AsyncGenerator,
    Callable,
    Generator,
    List,
    Optional,
    Union,
)

from loguru import logger
from pydantic import BaseModel

from llamabot.components.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    to_basemessage,
)
from llamabot.config import default_language_model

if TYPE_CHECKING:
    from litellm import CustomStreamWrapper, ModelResponse

    from llamabot.components.docstore import AbstractDocumentStore
    from llamabot.recorder import Span, SpanList

prompt_recorder_var = contextvars.ContextVar("prompt_recorder")


class SimpleBot:
    """Simple Bot that is primed with a system prompt, accepts a human message,
    and sends back a single response.

    This bot does not retain chat history by default, but can be configured
    to do so by passing in a chat memory component.

    :param system_prompt: The system prompt to use.
    :param temperature: The model temperature to use.
        See https://platform.openai.com/docs/api-reference/completions/create#completions/create-temperature
        for more information.
    :param memory: An optional chat memory component to use. If provided,
        the bot will retain chat history. For conversational memory, use
        `ChatMemory` (e.g., `lmb.ChatMemory()`). For RAG/document retrieval,
        use an `AbstractDocumentStore` (such as `BM25DocStore` or `LanceDBDocStore`).
    :param model_name: The name of the model to use.
    :param stream_target: The target to stream the response to.
        Should be one of ("stdout", "panel", "api").
    :param json_mode: Whether to print debug messages.
    :param api_key: The OpenAI API key to use.
    :param mock_response: A mock response to use, for testing purposes only.
    :param completion_kwargs: Additional keyword arguments to pass to the
        completion function of `litellm`. Pass ``api="responses"`` to route
        the call through LiteLLM's Responses API bridge (``responses/<id>``)
        without changing LiteLLM itself. That flag is consumed by LlamaBot
        and is not forwarded to LiteLLM.
    """

    def __init__(
        self,
        system_prompt: str,
        temperature=0.0,
        memory: Optional[AbstractDocumentStore] = None,
        model_name=default_language_model(),
        stream_target: str = "stdout",
        json_mode: bool = False,
        api_key: Optional[str] = None,
        mock_response: Optional[str] = None,
        **completion_kwargs,
    ):
        # Validate `stream_target.
        if stream_target not in ("stdout", "panel", "api", "none"):
            raise ValueError(
                f"stream_target must be one of ('stdout', 'panel', 'api', 'none'), got {stream_target}."
            )

        self.system_prompt = system_prompt
        if isinstance(system_prompt, str):
            self.system_prompt = SystemMessage(content=system_prompt)

        self.model_name = model_name
        self.stream_target = stream_target
        self.temperature = temperature
        self.memory = memory
        self.json_mode = json_mode
        self.api_key = api_key
        self.mock_response = mock_response
        self.completion_kwargs = completion_kwargs

        # Set special cases for for o1 models.
        if model_name in ["o1-preview", "o1-mini"]:
            self.system_prompt = HumanMessage(
                content=self.system_prompt.content,
            )
            self.temperature = 1.0
            self.stream_target = "none"

        # Single dictionary for all run metadata and metrics
        self.run_meta = {}

        # Track all trace_ids from this bot instance for span visualization
        self._trace_ids = []

    def compose_messages_for_human_messages(
        self,
        *human_messages: Union[str, BaseMessage, list[Union[str, BaseMessage]]],
    ) -> tuple[list[BaseMessage], list[BaseMessage]]:
        """Build the full message list and processed user messages for a chat turn.

        Shared by :meth:`__call__` and async bot wrappers.

        :param human_messages: Same inputs as :meth:`__call__`.
        :return: ``(messages, processed_messages)`` where ``messages`` is the full list
            sent to the model (system, memory, user) and ``processed_messages`` is the
            normalized user-side input from :func:`~llamabot.components.messages.to_basemessage`.
        """
        processed_messages = to_basemessage(human_messages)

        memory_messages = []
        if self.memory:
            memory_messages = self.memory.retrieve(
                query=f"From our conversation history, give me the most relevant information to the query, {[p.content for p in processed_messages]}"
            )

        messages = [self.system_prompt] + memory_messages + processed_messages
        return messages, processed_messages

    def record_span_message_metadata(
        self,
        outer_span: Span,
        messages: list[BaseMessage],
        processed_messages: list[BaseMessage],
    ) -> None:
        """Record standard input counts and query text on a span.

        :param outer_span: Active span for this call.
        :param messages: Full message list for the model.
        :param processed_messages: Normalized user messages for query extraction.
        """
        user_count = sum(1 for msg in messages if isinstance(msg, HumanMessage))
        assistant_count = sum(1 for msg in messages if isinstance(msg, AIMessage))
        outer_span["input_message_count"] = len(messages)
        outer_span["input_user_messages"] = user_count
        outer_span["input_assistant_messages"] = assistant_count
        outer_span["temperature"] = self.temperature

        query_content = " ".join(
            [
                msg.content if hasattr(msg, "content") else str(msg)
                for msg in processed_messages
            ]
        )
        outer_span["query"] = query_content[:500]

    def __call__(
        self, *human_messages: Union[str, BaseMessage, list[Union[str, BaseMessage]]]
    ) -> Union[AIMessage, Generator]:
        """Call the SimpleBot.

        :param human_messages: One or more human messages to use, or lists of messages.
        :return: The response to the human messages, primed by the system prompt.
        """
        # Create outer span for the entire bot call
        from llamabot.recorder import (
            Span,
            get_caller_variable_name,
            get_current_span,
            sqlite_log,
        )

        query_content = " ".join(
            [
                msg.content if hasattr(msg, "content") else str(msg)
                for msg in human_messages
            ]
        )
        operation_name = get_caller_variable_name(self)
        if operation_name is None:
            operation_name = "simplebot_call"

        current_span = get_current_span()
        if current_span:
            # Create child span using parent's trace_id
            outer_span = Span(
                operation_name,
                trace_id=current_span.trace_id,
                parent_span_id=current_span.span_id,
                query=query_content,
                model=self.model_name,
                temperature=self.temperature,
            )
            # Track trace_id for this bot instance (even for child spans)
            if outer_span.trace_id not in self._trace_ids:
                self._trace_ids.append(outer_span.trace_id)
        else:
            # No current span - create a new trace
            new_trace_id = str(uuid.uuid4())
            outer_span = Span(
                operation_name,
                trace_id=new_trace_id,
                query=query_content,
                model=self.model_name,
                temperature=self.temperature,
            )
            # Track trace_id for this bot instance
            if outer_span.trace_id not in self._trace_ids:
                self._trace_ids.append(outer_span.trace_id)
        with outer_span:
            with outer_span.span("compose_messages") as msg_span:
                messages, processed_messages = self.compose_messages_for_human_messages(
                    *human_messages
                )
                self.record_span_message_metadata(
                    outer_span, messages, processed_messages
                )
                msg_span["num_messages"] = len(messages)

            # make_response creates an llm_request span around the
            # litellm.completion() call.  When stream=True the returned
            # object is a lazy iterator — the actual token generation
            # happens during iteration, so we measure it separately.
            stream = self.stream_target != "none"
            response = make_response(self, messages, stream)

            with outer_span.span("stream_response") as stream_span:
                response = stream_chunks(response, target=self.stream_target)
                stream_span["streamed"] = stream

            with outer_span.span("process_response") as proc_span:
                tool_calls = extract_tool_calls(response)
                content = extract_content(response)
                response_message = AIMessage(content=content, tool_calls=tool_calls)
                proc_span["content_length"] = len(content) if content else 0

            # Record response content and metadata directly on outer span
            outer_span["response_length"] = len(content) if content else 0
            outer_span["response"] = (
                content[:500] if content else None
            )  # Truncate for storage
            outer_span["tool_calls_count"] = len(tool_calls) if tool_calls else 0

            # Record tool usage in span if any
            if tool_calls:
                tool_names = [call.function.name for call in tool_calls]
                outer_span["tool_calls"] = ", ".join(tool_names)
                outer_span["tool_calls_count"] = len(tool_calls)

            sqlite_log(self, messages + [response_message])
            if self.memory:
                self.memory.append(processed_messages[-1])
                self.memory.append(response_message)

            return response_message

    @property
    def spans(self) -> SpanList:
        """Return all spans from all bot calls as a SpanList.

        Queries spans associated with all trace_ids from this bot instance
        and returns them as a SpanList, which can be displayed in marimo notebooks.

        :return: SpanList containing all spans from this bot instance
        """
        if not self._trace_ids:
            from llamabot.recorder import SpanList

            return SpanList([])

        from llamabot.recorder import SpanList, get_spans

        all_spans_objects = []
        for trace_id in self._trace_ids:
            spans = get_spans(trace_id=trace_id)
            # SpanList is iterable, so we can extend with it
            all_spans_objects.extend(spans)

        return SpanList(all_spans_objects)

    def display_spans(self) -> str:
        """Display all spans from all bot calls as HTML.

        Queries spans associated with all trace_ids from this bot instance
        and generates an HTML visualization showing all spans from all calls.

        :return: HTML string for displaying spans in marimo notebooks
        """
        return self.spans._repr_html_()

    def generate_config_html(self) -> str:
        """Generate HTML representation of bot configuration.

        Creates a visual display of the bot's configuration including
        model settings, parameters, and system prompt using Nord color scheme.

        :return: HTML string showing bot configuration
        """
        # Extract memory class name if present
        memory_display = type(self.memory).__name__ if self.memory else "None"

        # Format completion_kwargs
        extra_params = ""
        if self.completion_kwargs:
            params_html = []
            for key, value in self.completion_kwargs.items():
                params_html.append(f"<tr><td>{key}</td><td>{str(value)}</td></tr>")
            extra_params = f"""
            <div style="margin-top: 1rem;">
                <div style="color: #2E3440; font-size: 1.05rem; font-weight: 600; border-bottom: 2px solid #5E81AC; padding-bottom: 0.5rem; margin-bottom: 0.75rem;">
                    Additional Parameters
                </div>
                <table style="width: 100%; border-collapse: collapse;">
                    {''.join(params_html)}
                </table>
            </div>
            """

        html = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 800px; padding: 1rem;">
            <div style="background: #E5E9F0; border-radius: 8px; padding: 1rem;">
                <div style="color: #2E3440; font-size: 1.1rem; font-weight: 600; border-bottom: 2px solid #5E81AC; padding-bottom: 0.5rem; margin-bottom: 1rem;">
                    SimpleBot Configuration
                </div>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr style="border-bottom: 1px solid #D8DEE9;">
                        <td style="padding: 0.5rem; font-weight: 600; color: #2E3440; width: 30%;">Model</td>
                        <td style="padding: 0.5rem; color: #2E3440; font-family: monospace;">{self.model_name}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #D8DEE9;">
                        <td style="padding: 0.5rem; font-weight: 600; color: #2E3440;">Temperature</td>
                        <td style="padding: 0.5rem; color: #2E3440; font-family: monospace;">{self.temperature}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #D8DEE9;">
                        <td style="padding: 0.5rem; font-weight: 600; color: #2E3440;">Stream</td>
                        <td style="padding: 0.5rem; color: #2E3440; font-family: monospace;">{self.stream_target}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #D8DEE9;">
                        <td style="padding: 0.5rem; font-weight: 600; color: #2E3440;">JSON Mode</td>
                        <td style="padding: 0.5rem; color: #2E3440; font-family: monospace;">{"Yes" if self.json_mode else "No"}</td>
                    </tr>
                    <tr>
                        <td style="padding: 0.5rem; font-weight: 600; color: #2E3440;">Memory</td>
                        <td style="padding: 0.5rem; color: #2E3440; font-family: monospace;">{memory_display}</td>
                    </tr>
                </table>
                {extra_params}
                <div style="margin-top: 1rem;">
                    <div style="color: #2E3440; font-size: 1.05rem; font-weight: 600; border-bottom: 2px solid #5E81AC; padding-bottom: 0.5rem; margin-bottom: 0.75rem;">
                        System Prompt
                    </div>
                    <div style="background: white; border-left: 3px solid #5E81AC; padding: 1rem; border-radius: 4px; color: #2E3440; white-space: pre-wrap; font-family: system-ui, sans-serif; line-height: 1.5;">
{self.system_prompt.content}</div>
                </div>
            </div>
        </div>
        """
        return html

    def _repr_html_(self) -> str:
        """Return HTML representation for marimo display.

        When a SimpleBot object is the last expression in a marimo cell,
        this method is automatically called to display the bot's configuration
        including system prompt, model settings, and parameters.

        :return: HTML string for displaying bot configuration
        """
        return self.generate_config_html()


# @spec CORE-RESP-001, CORE-RESP-002, CORE-RESP-003, CORE-RESP-010, CORE-RESP-011, CORE-RESP-022, CORE-SIMPLE-005
def completion_kwargs_for_messages(
    bot: SimpleBot, messages: list[BaseMessage], stream: bool
) -> dict:
    """Build keyword arguments for LiteLLM ``completion`` / ``acompletion``.

    Unsupported parameters such as ``temperature`` are omitted for
    Responses-only models. ``api="responses"`` is translated into LiteLLM's
    ``responses/<id>`` model prefix and is not forwarded.

    :param bot: Bot providing model name, temperature, tools, and related settings.
    :param messages: Chat messages in LlamaBot form.
    :param stream: Whether to request a streamed completion from the provider.
    :return: Keyword arguments dict suitable for ``litellm.completion`` / ``acompletion``.
    """
    from llamabot.bot.model_capabilities import (
        effective_completion_model,
        model_supports_temperature,
    )

    extra_kwargs = dict(bot.completion_kwargs)
    extra_kwargs.pop("api", None)
    model_name = effective_completion_model(bot.model_name, bot.completion_kwargs)
    if (
        model_name.startswith("responses/")
        and extra_kwargs.get("custom_llm_provider") is None
    ):
        extra_kwargs["custom_llm_provider"] = "openai"

    messages_dumped: list[dict] = [
        {
            k: v
            for k, v in m.model_dump(model_name=bot.model_name).items()
            if k in ("role", "content")
        }
        for m in messages
    ]
    completion_kwargs = dict(
        model=model_name,
        messages=messages_dumped,
        stream=stream,
    )
    if model_supports_temperature(model_name):
        completion_kwargs["temperature"] = bot.temperature
    completion_kwargs.update(extra_kwargs)
    if not model_supports_temperature(model_name):
        completion_kwargs.pop("temperature", None)

    if bot.mock_response:
        completion_kwargs["mock_response"] = bot.mock_response
    if bot.json_mode:
        if not hasattr(bot, "pydantic_model"):
            raise ValueError(
                "Please set a pydantic_model for this bot to use JSON mode!"
            )
        if not issubclass(getattr(bot, "pydantic_model"), BaseModel):
            raise ValueError("pydantic_model must be a Pydantic BaseModel class")

        completion_kwargs["response_format"] = getattr(bot, "pydantic_model")
    if bot.api_key:
        completion_kwargs["api_key"] = bot.api_key
    if hasattr(bot, "tools"):
        logger.debug(f"Passing in tools: {bot.tools}")
        completion_kwargs["tools"] = bot.tools
        tool_choice = getattr(bot, "tool_choice", "auto")
        completion_kwargs["tool_choice"] = tool_choice

    logger.debug("Completion kwargs: {}", completion_kwargs)
    return completion_kwargs


def model_supports_token_streaming(model_name: str) -> bool:
    """Return whether token-level streaming is requested for the model.

    ``o1-preview`` and ``o1-mini`` use non-streamed completions in LlamaBot.

    :param model_name: LiteLLM model identifier.
    :return: ``True`` if async streaming should use ``stream=True``.
    """
    return model_name not in ("o1-preview", "o1-mini")


def make_response(
    bot: SimpleBot, messages: list[BaseMessage], stream: bool = True
) -> ModelResponse | CustomStreamWrapper:
    """Make a response from the given messages.

    :param bot: A SimpleBot
    :param messages: A list of Messages.
    :return: A response object.
    """
    from llamabot.config import configured_litellm
    from llamabot.recorder import Span, get_current_span

    current_span = get_current_span()
    model_name = getattr(bot, "model_name", "unknown")
    if current_span:
        llm_span = current_span.span("llm_request", model=model_name)
    else:
        llm_span = Span("llm_request", model=model_name)

    with llm_span:
        kwargs = completion_kwargs_for_messages(bot, messages, stream)
        llm_span["num_messages"] = len(messages)
        llm_span["stream"] = stream
        litellm = configured_litellm()
        return litellm.completion(**kwargs)


async def make_async_response(
    bot: SimpleBot, messages: list[BaseMessage], stream: bool = True
) -> ModelResponse | CustomStreamWrapper:
    """Async variant of :func:`make_response` using ``litellm.acompletion``.

    :param bot: A SimpleBot or subclass with the same completion attributes.
    :param messages: A list of Messages.
    :param stream: Whether to request a streamed completion from the provider.
    :return: A ``ModelResponse`` or async stream wrapper from LiteLLM.
    """
    from llamabot.config import configured_litellm
    from llamabot.recorder import Span, get_current_span

    current_span = get_current_span()
    model_name = getattr(bot, "model_name", "unknown")
    if current_span:
        llm_span = current_span.span("llm_request", model=model_name)
    else:
        llm_span = Span("llm_request", model=model_name)

    with llm_span:
        kwargs = completion_kwargs_for_messages(bot, messages, stream)
        llm_span["num_messages"] = len(messages)
        llm_span["stream"] = stream
        litellm = configured_litellm()
        return await litellm.acompletion(**kwargs)


async def stream_tokens_for_messages(
    bot: SimpleBot,
    messages: list[BaseMessage],
    finalize: Callable[[ModelResponse], None] | None = None,
) -> AsyncGenerator[str, None]:
    """Yield assistant text deltas for a fully composed message list (async).

    After streaming completes, ``finalize`` receives the assembled
    :class:`litellm.types.utils.ModelResponse` from ``stream_chunk_builder``.

    :param bot: Bot instance passed to :func:`make_async_response`.
    :param messages: Full message list (system, memory, user, etc.).
    :param finalize: Optional callback invoked with the final assembled response.
    :return: Async generator of incremental text strings from the assistant.
    """
    stream = model_supports_token_streaming(bot.model_name)
    response = await make_async_response(bot, messages, stream=stream)
    chunks: list = []

    from litellm import ModelResponse, stream_chunk_builder

    if isinstance(response, ModelResponse):
        if finalize:
            finalize(response)
        content = extract_content(response)
        if content:
            yield content
        return

    async for chunk in response:
        chunks.append(chunk)
        choice = chunk.choices[0]
        delta_obj = getattr(choice, "delta", None)
        if delta_obj is None:
            continue
        if isinstance(delta_obj, dict):
            delta = delta_obj.get("content")
        else:
            delta = getattr(delta_obj, "content", None)
        if delta is not None:
            yield delta

    final = stream_chunk_builder(chunks)
    if finalize:
        finalize(final)


def stream_chunks(
    response: ModelResponse | CustomStreamWrapper, target="stdout"
) -> ModelResponse | Generator:
    """Stream the response from a `completion` call.

    This will work whether or not the response is actually streamed or not.

    :param response: The response from a `completion` call.
    :param target: The target to stream the response to.
    :return: The response from the `completion` call.
    """
    # Pass through if it's already a ModelResponse
    from litellm import ModelResponse, stream_chunk_builder

    if isinstance(response, ModelResponse):
        return response

    # Create a separate generator function for the streaming part
    def generate_stream():
        """Generate a stream of chunks from the response.

        This function is inside to prevent the outer `_stream_chunks` function
        from being a generator.

        :param response: The response from a `completion` call.
        :return: A generator of chunks.
        """
        chunks = []
        response_message = ""  # only used for target == 'panel'
        for chunk in response:
            chunks.append(chunk)
            delta = chunk.choices[0].delta["content"]
            if delta is not None:
                if target == "panel":
                    response_message += delta
                    yield response_message
                elif target == "api":
                    yield delta
        return stream_chunk_builder(chunks)

    # If we need to yield, return the generator
    if target in ["panel", "api"]:
        return generate_stream()

    # Otherwise, assume it's a generator of chunks
    chunks = []
    for chunk in response:
        chunks.append(chunk)
        delta = chunk.choices[0].delta["content"]
        if delta is not None:
            if target == "stdout":
                print(delta, end="")
    return stream_chunk_builder(chunks)


async def async_stream_chunks(
    bot: SimpleBot,
    response: ModelResponse | CustomStreamWrapper,
    target: str = "stdout",
) -> ModelResponse:
    """Assemble an async streamed completion into a single :class:`ModelResponse`.

    Mirrors :func:`stream_chunks` for responses from :func:`make_async_response`
    (non-streaming responses pass through unchanged).

    :param bot: Bot whose ``stream_target`` informs printing behavior.
    :param response: LiteLLM async stream or a completed model response.
    :param target: Same semantics as :func:`stream_chunks` (``stdout``, ``panel``, ``api``).
    :return: A fully assembled :class:`ModelResponse`.
    """
    from litellm import ModelResponse, stream_chunk_builder

    if isinstance(response, ModelResponse):
        return response

    chunks: list = []
    async for chunk in response:
        chunks.append(chunk)
        choice0 = chunk.choices[0]
        delta_obj = getattr(choice0, "delta", None)
        if delta_obj is None:
            continue
        if isinstance(delta_obj, dict):
            delta = delta_obj.get("content")
        else:
            delta = getattr(delta_obj, "content", None)
        if delta is not None and target == "stdout":
            print(delta, end="")

    return stream_chunk_builder(chunks)


def serialize_tool_arguments(args: Union[dict, str, None]) -> str:
    """Safely serialize tool arguments to JSON string.

    Handles cases where arguments might already be a JSON string,
    a dict, or None.

    :param args: Arguments that may be a dict, JSON string, or None
    :return: JSON string representation of arguments
    """
    if args is None:
        return "{}"
    if isinstance(args, str):
        # If it's already a string, validate it's valid JSON
        try:
            json.loads(args)  # Validate it's valid JSON
            return args  # Return as-is if valid
        except json.JSONDecodeError:
            # If not valid JSON, treat as a string argument value
            return json.dumps(args)
    # If it's a dict or other object, serialize it
    return json.dumps(args)


def extract_tool_calls(response) -> list:
    """Extract the tool calls from the response.

    Handles both structured tool_calls (OpenAI-style) and JSON in content field
    (Ollama-style models that return tool calls as JSON strings).

    :param response: The response from a `completion` call.
    :return: A list of tool calls.
    """
    from litellm import ChatCompletionMessageToolCall, Function

    message = response.choices[0].message
    tool_calls: List[ChatCompletionMessageToolCall] | NoneType = message.tool_calls

    # If structured tool_calls exist, return them
    if tool_calls is not None:
        return tool_calls

    # Fallback: Check if content contains JSON tool call
    # Some models (e.g., Ollama) return tool calls as JSON in content field
    if message.content:
        try:
            # Try to parse JSON from content
            content_json = json.loads(message.content.strip())

            # Handle wrapper format: {"tools": [...]}
            if isinstance(content_json, dict) and "tools" in content_json:
                content_json = content_json["tools"]

            # Check if it's a single tool call object
            if isinstance(content_json, dict) and "name" in content_json:
                # Single tool call: {"name": "tool_name", "arguments": {...}} or {"name": "tool_name", "parameters": {...}}
                tool_name = content_json.get("name", "unknown")
                # Support both "arguments" and "parameters" keys
                tool_args = (
                    content_json.get("arguments")
                    or content_json.get("parameters")
                    or {}
                )
                function = Function(
                    name=tool_name,
                    arguments=serialize_tool_arguments(tool_args),
                )
                tool_call = ChatCompletionMessageToolCall(
                    function=function, id=f"call_{tool_name}", type="function"
                )
                return [tool_call]

            # Check if it's a list of tool calls
            elif isinstance(content_json, list) and len(content_json) > 0:
                parsed_tool_calls = []
                for idx, tc in enumerate(content_json):
                    if isinstance(tc, dict) and "name" in tc:
                        tool_name = tc.get("name", "unknown")
                        # Support both "arguments" and "parameters" keys
                        tool_args = tc.get("arguments") or tc.get("parameters") or {}
                        function = Function(
                            name=tool_name,
                            arguments=serialize_tool_arguments(tool_args),
                        )
                        tool_call = ChatCompletionMessageToolCall(
                            function=function,
                            id=f"call_{tool_name}_{idx}",
                            type="function",
                        )
                        parsed_tool_calls.append(tool_call)
                if parsed_tool_calls:
                    return parsed_tool_calls

        except json.JSONDecodeError:
            # Content is not valid JSON - silently return empty list
            pass
        except (KeyError, TypeError):
            # Unexpected structure in JSON - log and return empty list
            # This handles cases where JSON structure doesn't match expected format
            pass

    return []


def extract_content(response) -> str:
    """Extract the content from the response.

    :param response: The response from a `completion` call.
    :return: The content of the response.
    """
    content: str | NoneType = response.choices[0].message.content
    if content is None:
        return ""
    return content


class AsyncSimpleBot(SimpleBot):
    """Async :class:`SimpleBot` with ``await`` and :meth:`stream_async`."""

    async def stream_async(
        self,
        *human_messages: Union[str, BaseMessage, list[Union[str, BaseMessage]]],
    ) -> AsyncGenerator[str, None]:
        """Stream assistant text deltas (same inputs as :meth:`SimpleBot.__call__`)."""
        from llamabot.recorder import sqlite_log

        messages, processed_messages = self.compose_messages_for_human_messages(
            *human_messages
        )

        def finalize(final) -> None:
            """Persist logging and memory after the stream is assembled.

            :param final: Assembled response from LiteLLM ``stream_chunk_builder``.
            """
            tool_calls = extract_tool_calls(final)
            content = extract_content(final)
            response_message = AIMessage(content=content, tool_calls=tool_calls)
            sqlite_log(self, messages + [response_message])
            if self.memory and processed_messages:
                self.memory.append(processed_messages[-1])
                self.memory.append(response_message)

        async for delta in stream_tokens_for_messages(
            self, messages, finalize=finalize
        ):
            yield delta

    async def __call__(
        self,
        *human_messages: Union[str, BaseMessage, list[Union[str, BaseMessage]]],
    ) -> AIMessage:
        """Async completion: same role as :meth:`SimpleBot.__call__`."""
        from llamabot.recorder import (
            Span,
            get_caller_variable_name,
            get_current_span,
            sqlite_log,
        )

        query_content = " ".join(
            [
                msg.content if hasattr(msg, "content") else str(msg)
                for msg in human_messages
            ]
        )
        operation_name = get_caller_variable_name(self)
        if operation_name is None:
            operation_name = "simplebot_call"

        current_span = get_current_span()
        if current_span:
            outer_span = Span(
                operation_name,
                trace_id=current_span.trace_id,
                parent_span_id=current_span.span_id,
                query=query_content,
                model=self.model_name,
                temperature=self.temperature,
            )
            if outer_span.trace_id not in self._trace_ids:
                self._trace_ids.append(outer_span.trace_id)
        else:
            new_trace_id = str(uuid.uuid4())
            outer_span = Span(
                operation_name,
                trace_id=new_trace_id,
                query=query_content,
                model=self.model_name,
                temperature=self.temperature,
            )
            if outer_span.trace_id not in self._trace_ids:
                self._trace_ids.append(outer_span.trace_id)

        with outer_span:
            messages, processed_messages = self.compose_messages_for_human_messages(
                *human_messages
            )
            self.record_span_message_metadata(outer_span, messages, processed_messages)

            result_holder: dict[str, AIMessage | None] = {"msg": None}

            def finalize(final) -> None:
                """Record span fields, logging, and memory from the final response.

                :param final: Assembled response from LiteLLM ``stream_chunk_builder``.
                """
                tool_calls = extract_tool_calls(final)
                content = extract_content(final)
                response_message = AIMessage(content=content, tool_calls=tool_calls)
                result_holder["msg"] = response_message
                outer_span["response_length"] = len(content) if content else 0
                outer_span["response"] = content[:500] if content else None
                outer_span["tool_calls_count"] = len(tool_calls) if tool_calls else 0
                if tool_calls:
                    tool_names = [call.function.name for call in tool_calls]
                    outer_span["tool_calls"] = ", ".join(tool_names)
                    outer_span["tool_calls_count"] = len(tool_calls)
                sqlite_log(self, messages + [response_message])
                if self.memory and processed_messages:
                    self.memory.append(processed_messages[-1])
                    self.memory.append(response_message)

            async for delta in stream_tokens_for_messages(
                self, messages, finalize=finalize
            ):
                if self.stream_target == "stdout":
                    print(delta, end="")

            response_message = result_holder["msg"]
            if response_message is None:
                raise RuntimeError("Async completion produced no assistant message")
            return response_message
