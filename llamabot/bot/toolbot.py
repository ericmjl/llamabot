"""ToolBot - A single-turn bot that can execute tools and :class:`AsyncToolBot`."""

from __future__ import annotations

from typing import AsyncGenerator, Callable, Dict, List, Optional, Union

from loguru import logger

from llamabot.bot.simplebot import (
    SimpleBot,
    async_stream_chunks,
    extract_tool_calls,
    make_async_response,
    make_response,
    stream_chunks,
    stream_tokens_for_messages,
)
from llamabot.components.chat_memory import ChatMemory
from llamabot.components.messages import AIMessage, BaseMessage
from llamabot.components.tools import DEFAULT_TOOLS
from llamabot.mcp.specs import MCPIntegrationOptions, MCPServerConfig
from llamabot.prompt_manager import prompt


@prompt("system")
def toolbot_sysprompt(globals_dict: dict = {}, categorized_vars: dict = None) -> str:
    """
    You are a ToolBot, an intelligent agent designed to analyze user requests and determine the most appropriate tool or function to execute.

    Your primary responsibilities:
    1. **Analyze the user's request** to understand what they want to accomplish
    2. **Select the most appropriate tool** from your available function toolkit
    3. **Extract or infer the necessary arguments** for the selected function
    4. **Return a single function call** with the proper arguments to execute

    ## Available Tools:
    You have access to tools through function calling. Each tool has detailed documentation in its docstring that explains:
    - When to use the tool
    - What parameters it expects
    - What it returns
    - Usage examples and guidelines

    ## Decision Process:
    When you receive a user request:
    - Break down what the user is asking for
    - Identify the core action or information needed
    - Map this to one of your available tools by reading their docstrings
    - Determine the required parameters/arguments
    - Make the function call with appropriate arguments

    Remember: You are a function selector and executor. Read the tool docstrings carefully to understand when and how to use each tool effectively.

    ## Available Global Variables:

    The available dataframes are:

    {% for name, class_name in categorized_vars.dataframes %}
    - {{ name }}: {{ class_name }}
    {% endfor %}

    The available callables are:

    {% for name, class_name in categorized_vars.callables %}
    - {{ name }}: {{ class_name }}
    {% endfor %}

    The available other variables are:

    {% for name, class_name in categorized_vars.other %}
    - {{ name }}: {{ class_name }}
    {% endfor %}
    """


class ToolBot(SimpleBot):
    """A single-turn bot that can execute tools.

    This bot is designed to analyze user requests and determine the most appropriate
    tool or function to execute. It's a generalization of other bot types, focusing
    on tool selection and execution rather than multi-turn conversation.

    :param system_prompt: The system prompt to use
    :param model_name: The name of the model to use
    :param tools: Optional list of additional tools to include
    :param chat_memory: Chat memory component for context retrieval
    :param completion_kwargs: Additional keyword arguments for completion
    :param mcp_servers: Optional MCP servers whose tools are appended after defaults.
    :param mcp_options: MCP integration options (timeouts, allow/deny lists).
    """

    def __init__(
        self,
        system_prompt: str,
        model_name: str,
        tools: Optional[List[Callable]] = None,
        chat_memory: Optional[ChatMemory] = None,
        mcp_servers: Optional[List[MCPServerConfig]] = None,
        mcp_options: Optional[MCPIntegrationOptions] = None,
        **completion_kwargs,
    ):
        super().__init__(
            system_prompt=system_prompt,
            model_name=model_name,
            **completion_kwargs,
        )

        self._mcp_manager = None
        mcp_tool_list: List[Callable] = []
        if mcp_servers:
            # Imported lazily: pulling in the MCP client stack at module level
            # would tax every `from llamabot import ToolBot` even when no MCP
            # servers are configured.
            from llamabot.mcp.manager import MCPClientManager

            self._mcp_manager = MCPClientManager(mcp_servers, mcp_options)
            self._mcp_manager.start()
            mcp_tool_list = self._mcp_manager.llamabot_tools()

        # Use tools as-is if provided (they already include DEFAULT_TOOLS from AgentBot)
        # Only add DEFAULT_TOOLS if no tools are provided or if DEFAULT_TOOLS aren't already present
        if tools is None or len(tools) == 0:
            all_tools = DEFAULT_TOOLS
        else:
            # Check if DEFAULT_TOOLS are already in the provided tools list
            # (AgentBot includes them, but direct ToolBot calls might not)
            default_tool_names = {tool.__name__ for tool in DEFAULT_TOOLS}
            provided_tool_names = {tool.__name__ for tool in tools}

            if default_tool_names.issubset(provided_tool_names):
                # DEFAULT_TOOLS already included (from AgentBot), use as-is
                all_tools = tools
            else:
                # DEFAULT_TOOLS not included (direct ToolBot call), add them
                all_tools = DEFAULT_TOOLS + tools

        all_tools = list(all_tools) + mcp_tool_list
        self.tools = [f.json_schema for f in all_tools]
        self.name_to_tool_map = {f.__name__: f for f in all_tools}
        self.chat_memory = chat_memory or ChatMemory()

    def lookup_tool(self, name: str):
        """Return the tool named *name*, or an error message if it is unknown.

        ``name_to_tool_map.get(name)`` returns ``None`` for missing names, which
        used to silently end an agent run. This method returns a string the
        model can read, listing the tools that are actually registered.

        :param name: Tool name chosen by the model.
        :return: The tool callable, or an error string if *name* is unknown.
        """
        from llamabot.components.tools import format_unknown_tool_error

        mapped = self.name_to_tool_map.get(name)
        if mapped is None:
            return format_unknown_tool_error(name, list(self.name_to_tool_map))
        return mapped

    def close_mcp(self) -> None:
        """Close MCP sessions opened via ``mcp_servers``."""
        if self._mcp_manager is not None:
            self._mcp_manager.close()
            self._mcp_manager = None

    def compose_tool_messages(
        self,
        *messages: Union[str, BaseMessage, list[Union[str, BaseMessage]], Callable],
        execution_history: Optional[List[Dict]] = None,
    ) -> tuple[list[BaseMessage], list[BaseMessage]]:
        """Build the message list for tool selection and the user message list for memory.

        Shared by :meth:`__call__` and :class:`AsyncToolBot`.

        :param messages: Same as :meth:`__call__`.
        :param execution_history: Optional prior tool execution context.
        :return: ``(message_list, user_messages)`` for the model and chat memory updates.
        """
        from llamabot.components.messages import (
            HumanMessage,
            SystemMessage,
            to_basemessage,
        )

        processed_messages = []
        for msg in messages:
            if callable(msg):
                result = msg()
                if not isinstance(result, str):
                    raise ValueError("Callable function must return a string")
                processed_messages.append(HumanMessage(content=result))
            else:
                processed_messages.append(msg)

        user_messages = to_basemessage(processed_messages)

        message_list = [self.system_prompt]
        if self.chat_memory and user_messages:
            message_list.extend(self.chat_memory.retrieve(user_messages[0].content))

        if execution_history:
            history_context = "Previously called tools:\n"
            for call in execution_history[-5:]:
                tool_name = call.get("tool_name", "unknown")
                args = call.get("args", {})
                result = call.get("result", "")
                was_cached = call.get("was_cached", False)
                cache_indicator = " (cached)" if was_cached else ""
                history_context += (
                    f"- {tool_name}({args}) -> {result}{cache_indicator}\n"
                )

            history_message = SystemMessage(content=history_context)
            message_list.append(history_message)

        message_list.extend(user_messages)
        return message_list, user_messages

    def __call__(
        self,
        *messages: Union[str, BaseMessage, list[Union[str, BaseMessage]], Callable],
        execution_history: Optional[List[Dict]] = None,
    ):
        """Process messages and return tool calls.

        :param messages: One or more messages to process. Can be strings, BaseMessage objects, or callable functions.
        :param execution_history: Optional list of previously executed tool calls for context
        :return: List of tool calls to execute
        """
        from llamabot.recorder import Span, get_current_span

        current_span = get_current_span()
        if current_span:
            llm_span = current_span.span("toolbot_llm_call", model=self.model_name)
        else:
            llm_span = Span("toolbot_llm_call", model=self.model_name)

        with llm_span:
            message_list, user_messages = self.compose_tool_messages(
                *messages, execution_history=execution_history
            )

            # Execute the plan
            stream = self.stream_target != "none"
            logger.debug("Message list: {}", message_list)
            response = make_response(self, message_list, stream=stream)
            response = stream_chunks(response, target=self.stream_target)
            logger.debug("Response: {}", response)

            # Log detailed response structure for debugging tool call issues
            try:
                if hasattr(response, "choices") and hasattr(
                    response.choices, "__len__"
                ):
                    choices_len = len(response.choices)
                    if choices_len > 0:
                        message = response.choices[0].message
                        tool_calls_attr = getattr(message, "tool_calls", None)
                        content_attr = getattr(message, "content", None)
                        logger.debug("Response message.tool_calls: {}", tool_calls_attr)
                        logger.debug("Response message.content: {}", content_attr)
            except (TypeError, AttributeError):
                # Skip logging if response doesn't support len() (e.g., Mock objects in tests)
                pass

            tool_calls = extract_tool_calls(response)

            # Capture content for auto-route fallback (coding-agent termination):
            # when the model returns text without a tool call, DecideNode uses
            # this to auto-route to respond_to_user instead of crashing.
            try:
                if hasattr(response, "choices") and response.choices:
                    self._last_content = getattr(
                        response.choices[0].message, "content", None
                    )
                else:
                    self._last_content = None
            except (TypeError, AttributeError):
                self._last_content = None

            # Log if we parsed tool calls from JSON content (for debugging)
            try:
                if (
                    tool_calls
                    and hasattr(response, "choices")
                    and hasattr(response.choices, "__len__")
                ):
                    choices_len = len(response.choices)
                    if choices_len > 0:
                        message = response.choices[0].message
                        if message.tool_calls is None and message.content:
                            logger.debug(
                                "Parsed tool calls from JSON content for model {}: {}",
                                self.model_name,
                                [tc.function.name for tc in tool_calls],
                            )
            except (TypeError, AttributeError):
                # Skip logging if response doesn't support len() (e.g., Mock objects in tests)
                pass

            if user_messages:
                self.chat_memory.append(user_messages[0])
                self.chat_memory.append(AIMessage(content=str(tool_calls)))

            llm_span["chosen_tools"] = str(
                [tc.function.name for tc in tool_calls] if tool_calls else []
            )
            return tool_calls


class AsyncToolBot(ToolBot):
    """Async :class:`ToolBot`.

    :meth:`__call__` uses LiteLLM ``acompletion`` and :func:`~llamabot.bot.simplebot.async_stream_chunks`
    (no :func:`asyncio.to_thread` around the completion). For sync tool selection on a worker
    thread, use :class:`ToolBot` or ``await asyncio.to_thread(bot, ...)``.
    """

    async def stream_async(
        self,
        *messages: Union[str, BaseMessage, list[Union[str, BaseMessage]], Callable],
        execution_history: Optional[List[Dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream assistant text for tool selection (same inputs as :meth:`ToolBot.__call__`)."""
        message_list, user_messages = self.compose_tool_messages(
            *messages, execution_history=execution_history
        )
        logger.debug("Message list: {}", message_list)

        def finalize(final) -> None:
            """Append tool-call results to chat memory after streaming completes.

            :param final: Assembled response from LiteLLM ``stream_chunk_builder``.
            """
            tool_calls = extract_tool_calls(final)
            if user_messages:
                self.chat_memory.append(user_messages[0])
                self.chat_memory.append(AIMessage(content=str(tool_calls)))

        async for delta in stream_tokens_for_messages(
            self, message_list, finalize=finalize
        ):
            yield delta

    async def __call__(
        self,
        *messages: Union[str, BaseMessage, list[Union[str, BaseMessage]], Callable],
        execution_history: Optional[List[Dict]] = None,
    ) -> list:
        """Async tool selection via ``acompletion`` (same contract as :meth:`ToolBot.__call__`)."""
        from llamabot.recorder import Span, get_current_span

        current_span = get_current_span()
        if current_span:
            llm_span = current_span.span("toolbot_llm_call", model=self.model_name)
        else:
            llm_span = Span("toolbot_llm_call", model=self.model_name)

        with llm_span:
            message_list, user_messages = self.compose_tool_messages(
                *messages, execution_history=execution_history
            )

            stream = self.stream_target != "none"
            logger.debug("Message list: {}", message_list)
            response = await make_async_response(self, message_list, stream=stream)
            final = await async_stream_chunks(self, response, target=self.stream_target)
            logger.debug("Response: {}", final)

            try:
                if hasattr(final, "choices") and hasattr(final.choices, "__len__"):
                    choices_len = len(final.choices)
                    if choices_len > 0:
                        message = final.choices[0].message
                        tool_calls_attr = getattr(message, "tool_calls", None)
                        content_attr = getattr(message, "content", None)
                        logger.debug("Response message.tool_calls: {}", tool_calls_attr)
                        logger.debug("Response message.content: {}", content_attr)
            except (TypeError, AttributeError):
                pass

            tool_calls = extract_tool_calls(final)

            # Capture content for auto-route fallback (coding-agent termination).
            try:
                if hasattr(final, "choices") and final.choices:
                    self._last_content = getattr(
                        final.choices[0].message, "content", None
                    )
                else:
                    self._last_content = None
            except (TypeError, AttributeError):
                self._last_content = None

            try:
                if (
                    tool_calls
                    and hasattr(final, "choices")
                    and hasattr(final.choices, "__len__")
                ):
                    choices_len = len(final.choices)
                    if choices_len > 0:
                        message = final.choices[0].message
                        if message.tool_calls is None and message.content:
                            logger.debug(
                                "Parsed tool calls from JSON content for model {}: {}",
                                self.model_name,
                                [tc.function.name for tc in tool_calls],
                            )
            except (TypeError, AttributeError):
                pass

            if user_messages:
                self.chat_memory.append(user_messages[0])
                self.chat_memory.append(AIMessage(content=str(tool_calls)))

            llm_span["chosen_tools"] = str(
                [tc.function.name for tc in tool_calls] if tool_calls else []
            )
            return tool_calls
