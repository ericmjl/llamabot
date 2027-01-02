"""A module implementing an agent-based bot that uses PocketFlow for orchestration.

This module provides the AgentBot class, which combines language model capabilities
with PocketFlow graph-based orchestration to execute tools based on user input.
The bot uses a decision-making node to determine which tools to call
and in what order, making it suitable for complex, multi-step tasks.
"""

from __future__ import annotations

from typing import Callable, List, Optional


def reset_turn_state(shared: dict) -> None:
    """Reset per-turn control-flow state at the start of a query.

    AgentBot reuses ``shared`` across calls so conversation memory and
    globals persist. Iteration counters, the forced-termination flag, and
    leftover queued tool calls must not leak from one query into the next.

    :param shared: The bot's shared-state dictionary.
    """
    shared["iteration_count"] = 0
    shared["_force_terminate"] = False
    shared["pending_tool_calls"] = []


def _validate_tools(tools: List[Callable]) -> None:
    """Validate that all tools are properly decorated with @tool.

    Tools decorated with `@tool` will automatically have the required attributes.

    :param tools: List of tool functions to validate
    :raises ValueError: If any tool is not properly decorated
    """
    invalid_tools = []
    for tool_func in tools:
        issues = []

        # Check for @tool decorator (has json_schema attribute)
        if not hasattr(tool_func, "json_schema"):
            issues.append("missing @tool decorator")

        # Check for AgentBot integration (has func attribute)
        if not hasattr(tool_func, "func"):
            issues.append("missing AgentBot integration (use @tool)")

        # Check for loopback_name attribute
        if not hasattr(tool_func, "loopback_name"):
            issues.append("missing loopback_name attribute")

        if issues:
            tool_name = getattr(tool_func, "__name__", str(tool_func))
            invalid_tools.append((tool_name, issues))

    if invalid_tools:
        error_parts = ["The following tools are not properly decorated:"]
        for tool_name, issues in invalid_tools:
            error_parts.append(f"\n  - {tool_name}:")
            for issue in issues:
                error_parts.append(f"    • {issue}")

        error_parts.append("\nTo fix this, decorate your tools like this:")
        error_parts.append("\n  from llamabot.components.tools import tool")
        error_parts.append("\n  @tool")
        error_parts.append("  def your_tool(arg: str) -> str:")
        error_parts.append("      return arg")
        error_parts.append("\n  bot = AgentBot(tools=[your_tool])")
        error_parts.append("\n  # For terminal tools, use:")
        error_parts.append("  @tool(loopback_name=None)")
        error_parts.append("  def terminal_tool(arg: str) -> str:")
        error_parts.append("      return arg")

        raise ValueError("\n".join(error_parts))


class AgentBot:
    """An AgentBot that uses PocketFlow for tool orchestration.

    This bot requires user-provided tools to be decorated with `@tool`. It creates
    a decision node that uses ToolBot to select tools and executes them through
    a PocketFlow graph.

    Optionally pass ``mcp_servers`` / ``mcp_options`` to attach FastMCP-discovered
    tools from stdio or HTTP/SSE servers (see :mod:`llamabot.mcp`). Call
    :meth:`close_mcp` when the bot is discarded.

    **Tool Requirements:**
    Tools must be decorated with `@tool` before being passed to AgentBot. Example:

    ```python
    from llamabot.components.tools import tool

    @tool
    def my_tool(arg: str) -> str:
        return arg

    bot = AgentBot(tools=[my_tool])
    ```

    For terminal tools (like `respond_to_user`), use `@tool(loopback_name=None)`.

    **Observability:**
    Span-based logging is enabled by default. You can customize it:

    ```python
    @tool
    def my_tool(arg: str) -> str:
        return arg
    ```

    :param tools: List of tools decorated with @tool (which applies @nodeify automatically)
    :param decide_node: Optional custom decision node (defaults to DecideNode).
        If provided, overrides `system_prompt` parameter.
    :param system_prompt: System prompt string for decision-making.
        If None, uses the default `decision_bot_system_prompt` from `llamabot.prompt_library.agentbot`.
        Only used if `decide_node` is None.
    :param model_name: The name of the model to use for decision making
    :param max_iterations: Maximum number of tool calls before forcing termination.
        If None, no limit is enforced. Defaults to None.
    :param completion_kwargs: Additional keyword arguments to pass to the
        completion function of `litellm` (e.g., `api_base`, `api_key`).
    :param mcp_servers: Optional MCP servers whose tools are merged after Python tools.
    :param mcp_options: Options for MCP startup and tool namespacing (see :class:`~llamabot.mcp.specs.MCPIntegrationOptions`).
    :raises ValueError: If any tool is not properly decorated with @tool
    """

    def __init__(
        self,
        tools: List[Callable],
        decide_node=None,
        system_prompt: Optional[str] = None,
        model_name: str = "gpt-5.2",
        max_iterations: Optional[int] = None,
        mcp_servers=None,
        mcp_options=None,
        **completion_kwargs,
    ):
        from llamabot.components.pocketflow import DECIDE_NODE_ACTION, DecideNode
        from llamabot.components.tools import DEFAULT_TOOLS
        from llamabot.mcp.manager import MCPClientManager
        from pocketflow import Flow

        self._mcp_manager = None
        mcp_tool_list: List[Callable] = []
        if mcp_servers:
            self._mcp_manager = MCPClientManager(mcp_servers, mcp_options)
            self._mcp_manager.start()
            mcp_tool_list = self._mcp_manager.llamabot_tools()

        # Validate that all user-provided tools are properly decorated
        _validate_tools(tools)
        _validate_tools(mcp_tool_list)

        # Combine default, user Python tools, and MCP-backed tools
        all_tools = list(DEFAULT_TOOLS) + list(tools) + mcp_tool_list

        self.tools = all_tools

        # Create decide node if not provided
        if decide_node is None:
            # Generate default system prompt if not provided
            if system_prompt is None:
                from llamabot.components.messages import BaseMessage
                from llamabot.prompt_library.agentbot import decision_bot_system_prompt

                prompt_result = decision_bot_system_prompt()
                if isinstance(prompt_result, BaseMessage):
                    system_prompt = prompt_result.content
                else:
                    system_prompt = prompt_result

            decide_node = DecideNode(
                tools=all_tools,
                system_prompt=system_prompt,
                model_name=model_name,
                max_iterations=max_iterations,
                **completion_kwargs,
            )

        self.decide_node = decide_node
        self.max_iterations = max_iterations

        # Always ensure decide_node has the correct tools
        # This ensures consistency even when a custom decide_node is provided
        if hasattr(decide_node, "tools"):
            decide_node.tools = all_tools

        # Build PocketFlow graph: connect tools to decide node
        for tool_node in all_tools:
            # Get the function name - could be from .func or .name attribute
            if hasattr(tool_node, "func"):
                tool_name = tool_node.func.__name__
            elif hasattr(tool_node, "name"):
                tool_name = tool_node.name
            else:
                tool_name = tool_node.__name__

            self.decide_node - tool_name >> tool_node
            # Always wire a loopback so a tool error can return to DecideNode
            # even for terminal tools (which return None on success).
            loopback = getattr(tool_node, "loopback_name", None) or DECIDE_NODE_ACTION
            tool_node - loopback >> self.decide_node

        # Self-loop so unknown-tool / bad-JSON errors can retry the decision.
        self.decide_node - DECIDE_NODE_ACTION >> self.decide_node

        # Create the flow
        self.flow = Flow(start=self.decide_node)

        # Initialize shared state
        self.shared = dict(memory=[], globals_dict={})

        # Track all trace_ids from this bot instance for span visualization
        self._trace_ids = []

    def close_mcp(self) -> None:
        """Close MCP sessions opened via ``mcp_servers`` constructor arguments.

        Safe to call multiple times. Does not affect Python-only tools.
        """
        if self._mcp_manager is not None:
            self._mcp_manager.close()
            self._mcp_manager = None

    def __call__(self, query: str, globals_dict: Optional[dict] = None):
        """Execute the agent with a query.

        :param query: The user's query string
        :param globals_dict: Optional dictionary of global variables from the calling context.
            This allows tools like `return_object_to_user` to access variables from the
            calling scope (e.g., from a notebook's globals()). If provided, updates the
            globals_dict in shared state. If None, preserves existing globals_dict.
        :return: The result from running the flow
        """
        from llamabot.recorder import (
            Span,
            get_caller_variable_name,
            get_current_span,
        )

        # Initialize shared state if it doesn't exist
        if not hasattr(self, "shared") or self.shared is None:
            self.shared = dict(memory=[], globals_dict={})

        # Per-turn counters and queued calls must not carry over from a
        # previous query; memory and globals_dict are preserved.
        reset_turn_state(self.shared)

        # Preserve memory and append the new query
        if "memory" not in self.shared:
            self.shared["memory"] = []
        self.shared["memory"].append(query)

        # Update globals_dict if provided, otherwise preserve existing
        if globals_dict is not None:
            # Merge with existing globals_dict to preserve any variables created during execution
            if "globals_dict" not in self.shared:
                self.shared["globals_dict"] = {}
            # Update with new globals_dict (this will add new keys and update existing ones)
            self.shared["globals_dict"].update(globals_dict)

        # Ensure globals_dict exists
        if "globals_dict" not in self.shared:
            self.shared["globals_dict"] = {}

        # Create span for agent execution
        import uuid

        # Try to get the variable name from the calling frame
        operation_name = get_caller_variable_name(self)
        if operation_name is None:
            operation_name = "agentbot_call"

        # Check if there's a current span - if so, create a child span
        current_span = get_current_span()
        if current_span:
            # Create child span using parent's trace_id
            agent_span = Span(
                operation_name,
                trace_id=current_span.trace_id,
                parent_span_id=current_span.span_id,
                query=query,
                max_iterations=self.max_iterations,
            )
            # Track trace_id for this bot instance (even for child spans)
            if agent_span.trace_id not in self._trace_ids:
                self._trace_ids.append(agent_span.trace_id)
        else:
            # No current span - create a new trace
            new_trace_id = str(uuid.uuid4())
            agent_span = Span(
                operation_name,
                trace_id=new_trace_id,
                query=query,
                max_iterations=self.max_iterations,
            )
            # Track trace_id for this bot instance
            if agent_span.trace_id not in self._trace_ids:
                self._trace_ids.append(agent_span.trace_id)
        with agent_span:
            # Store trace_id in shared state so nodes can access it
            self.shared["trace_id"] = agent_span.trace_id
            # Run the flow
            self.flow.run(self.shared)
            # Record result in span
            result = self.shared.get("result")
            agent_span["result"] = str(result)[:200] if result else None
            agent_span["iterations"] = self.shared.get("iteration_count", 0)
            return result

    def _display_(self):
        """Display the agent's flow graph as a Mermaid diagram.

        Requires marimo to be installed in the environment.

        :return: A marimo Mermaid visualization
        :raises ImportError: If marimo is not installed
        """
        try:
            import marimo as mo
        except ImportError:
            raise ImportError(
                "marimo is required for AgentBot visualization. "
                "Please install marimo in your environment."
            )
        from llamabot.components.pocketflow import flow_to_mermaid

        return mo.mermaid(flow_to_mermaid(self.flow))

    @property
    def spans(self):
        """Return all spans from all bot calls as a SpanList.

        Queries spans associated with all trace_ids from this bot instance
        and returns them as a SpanList, which can be displayed in marimo notebooks.

        :return: SpanList containing all spans from this bot instance
        """
        from llamabot.recorder import SpanList, get_spans

        if not self._trace_ids:
            return SpanList([])

        # Collect all spans from all trace_ids for this bot instance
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

    def _repr_html_(self) -> str:
        """Return HTML representation for marimo display.

        When an AgentBot object is the last expression in a marimo cell,
        this method is automatically called to display the PocketFlow graph structure.

        To view spans instead, use the `.spans` property: `bot.spans`

        :return: HTML string for displaying the PocketFlow graph
        """
        # Return the graph visualization instead of spans
        # Users can access spans via bot.spans property
        try:
            import marimo as mo
        except ImportError:
            return '<div style="padding: 1rem; color: #2E3440;">marimo is required for AgentBot visualization. Please install marimo.</div>'
        from llamabot.components.pocketflow import flow_to_mermaid

        # Get the mermaid diagram and convert to HTML
        mermaid_diagram = flow_to_mermaid(self.flow)
        mermaid_element = mo.mermaid(mermaid_diagram)
        # Marimo elements have _repr_html_() method
        if hasattr(mermaid_element, "_repr_html_"):
            return mermaid_element._repr_html_()
        # Fallback: wrap mermaid diagram in HTML
        return f'<div class="mermaid">{mermaid_diagram}</div>'
