"""PocketFlow node components for LlamaBot."""

import inspect
import json
import traceback
from typing import Callable, List, Optional, Tuple

from loguru import logger

try:
    from pocketflow import Node
except ImportError as e:  # @spec IMP-BND-005
    raise ImportError(
        "pocketflow is required for AgentBot tools and nodeify. "
        "Install it with `pip install llamabot[agent]`."
    ) from e

from llamabot.recorder import Span, get_current_span

# Constant for the default loopback action name
DECIDE_NODE_ACTION = "decide"


def tool_routing_name(tool_node: Callable) -> str:
    """Return the PocketFlow routing name for a tool node.

    :param tool_node: A ``@tool`` / FuncNode instance or a plain callable.
    :return: Function name used as the graph edge label.
    """
    if hasattr(tool_node, "func"):
        return tool_node.func.__name__
    if hasattr(tool_node, "name"):
        return tool_node.name
    return tool_node.__name__


def available_tool_names(tools: List[Callable]) -> List[str]:
    """Return routing names for the given tools, in registration order.

    :param tools: Tool callables or FuncNode wrappers.
    :return: List of tool names the model may call.
    """
    return [tool_routing_name(item) for item in tools]


def parse_tool_call_arguments(func_args_json) -> Tuple[Optional[dict], Optional[str]]:
    """Parse tool-call arguments from a JSON string.

    :param func_args_json: JSON string (or already-parsed dict) of keyword args.
    :return: ``(parsed_dict, None)`` on success, or ``(None, error_message)``
        when the payload is not a JSON object.
    """
    if isinstance(func_args_json, dict):
        return func_args_json, None
    try:
        parsed = json.loads(func_args_json)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, (
            f"Failed to parse tool call arguments as JSON: {exc}. "
            "Retry the tool call with a valid JSON object for arguments."
        )
    if not isinstance(parsed, dict):
        return None, (
            "Tool call arguments must be a JSON object (a dictionary of "
            f"parameter names to values), not {type(parsed).__name__}."
        )
    return parsed, None


def select_tool_route(
    prep_res: dict,
    func_name: str,
    func_args_json,
    tools: List[Callable],
    span_obj: Optional[Span] = None,
) -> str:
    """Validate a selected tool and store parsed arguments on *prep_res*.

    Unknown names and malformed JSON are written into ``prep_res["memory"]``
    so the model can recover. In those cases the returned action is
    ``DECIDE_NODE_ACTION`` (DecideNode self-loop).

    :param prep_res: Shared/prep state for this decision step.
    :param func_name: Tool name chosen by the model.
    :param func_args_json: JSON string of keyword arguments.
    :param tools: Registered tools for this agent.
    :param span_obj: Optional span for observability.
    :return: Tool name to route to, or ``DECIDE_NODE_ACTION`` to retry.
    """
    from llamabot.components.tools import format_unknown_tool_error

    known_names = available_tool_names(tools)
    if func_name not in known_names:
        message = format_unknown_tool_error(func_name, known_names)
        logger.warning(message)
        prep_res.setdefault("memory", []).append(message)
        prep_res["retry_decision"] = True
        if span_obj:
            span_obj["unknown_tool"] = func_name
            span_obj.log("unknown_tool", tool_name=func_name)
        return DECIDE_NODE_ACTION

    func_args, parse_error = parse_tool_call_arguments(func_args_json)
    if parse_error is not None:
        logger.warning(parse_error)
        prep_res.setdefault("memory", []).append(parse_error)
        prep_res["retry_decision"] = True
        if span_obj:
            span_obj["json_parse_error"] = True
            span_obj.log("json_parse_error", error=parse_error)
        return DECIDE_NODE_ACTION

    if span_obj:
        span_obj["chosen_tool"] = func_name
        span_obj.log("tool_selected", tool_name=func_name)

    iteration_count = prep_res.get("iteration_count", "unknown")
    logger.info(f"DecideNode chose tool: {func_name} (iteration: {iteration_count})")

    prep_res["func_call"] = func_args
    return func_name


def format_result_for_history(result):
    """Create a compact, JSON-safe representation of a tool result.

    :param result: Tool execution result.
    :return: JSON-serializable primitive or stringified representation.
    """
    if isinstance(result, (str, int, float, bool)) or result is None:
        return result
    if isinstance(result, list):
        return [format_result_for_history(item) for item in result]
    if isinstance(result, dict):
        return {
            str(key): format_result_for_history(value) for key, value in result.items()
        }
    return str(result)


def nodeify(func=None, *, loopback_name: str = DECIDE_NODE_ACTION):
    """Decorator to turn a function into a PocketFlow Node.

    This decorator wraps a function (or a @tool-decorated function) in a FuncNode,
    which is a PocketFlow Node that can execute the function and route back to
    a decision node in the flow graph.

    **Interaction with @tool decorator:**
    The `@tool` decorator automatically applies `@nodeify` internally, so you
    typically don't need to use `@nodeify` directly. However, if you need to
    manually nodeify a function, `@nodeify` works seamlessly with `@tool` decorated
    functions. When wrapping a `@tool` function, the FuncNode preserves access to
    the tool's `json_schema` attribute (via `__getattr__` proxying), allowing ToolBot
    to discover and use the tool. **Important:** `@nodeify` must be applied last
    (outermost decorator) so it wraps the `@tool`-decorated function.

    **Note:** For most use cases, use `@tool` which handles nodeification automatically.
    Only use `@nodeify` directly if you need fine-grained control over the nodeification
    process.

    **Decorator usage patterns:**
    - Without parentheses: `@nodeify` or `@nodeify(loopback_name=None)`
    - With parentheses: `nodeify(my_function)` or `nodeify(loopback_name="decide")(my_function)`

    **Loopback behavior:**
    - If `loopback_name` is a string (default: "decide"), the node will route back
      to the decision node after execution, allowing multi-step tool execution.
    - If `loopback_name` is `None`, the node is terminal and execution stops after
      this node completes (e.g., `respond_to_user`).

    **PocketFlow integration:**
    The returned FuncNode is a subclass of PocketFlow's `Node` base class, implementing
    the required `prep`, `exec`, and `post` methods. The `exec` method calls the
    wrapped function with arguments from the shared state's `func_call` dictionary.

    **Observability:**
    Span tracking is handled by the `@span` decorator (typically applied via `@tool`),
    not by `nodeify` itself. This maintains single responsibility: `nodeify` handles
    PocketFlow integration, while `@tool` handles observability.

    :param func: The function to wrap (when used without parentheses)
    :param loopback_name: The action name to use when looping back to the decide node.
                          Defaults to `DECIDE_NODE_ACTION` ("decide"). Set to `None`
                          for terminal nodes that don't loop back.
    :return: A FuncNode instance wrapping the function
    """

    def decorator(func):
        """Wrap a function in a FuncNode.

        :param func: The function to wrap
        :return: A FuncNode instance
        """

        class FuncNode(Node):
            """A PocketFlow Node that wraps a callable function."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.loopback_name = loopback_name
                # Store reference to the original function
                self.func = func

            @property
            def name(self):
                """Return the name of the wrapped function.

                :return: The function name
                """
                return self.func.__name__

            def prep(self, shared):
                """Prepare the node for execution.

                :param shared: Shared state dictionary
                :return: The shared state
                """
                return shared

            def exec(self, prep_result):
                """Execute the wrapped function.

                Exceptions are caught and returned as an error dict so the
                decision node can recover instead of aborting the flow.

                :param prep_result: Prepared result from prep method
                :return: The result of calling the function, or an error dict
                """
                try:
                    func_call = prep_result.get("func_call", {}).copy()
                    globals_dict = prep_result.get("globals_dict", {})
                    sig = inspect.signature(self.func)
                    if "_globals_dict" in sig.parameters:
                        func_call["_globals_dict"] = globals_dict
                    return self.func(**func_call)
                except Exception as exc:
                    logger.exception(
                        "Tool {} raised {}; returning error to the model",
                        self.func.__name__,
                        type(exc).__name__,
                    )
                    return {
                        "error": (
                            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                        )
                    }

            def post(self, shared, prep_result, exec_res):
                """Post-process the execution result.

                :param shared: Shared state dictionary
                :param prep_result: Prepared result from prep method
                :param exec_res: Execution result
                :return: Loopback name or None for terminal nodes
                """
                # Format error dicts nicely for the LLM to see in memory
                if isinstance(exec_res, dict) and "error" in exec_res:
                    # Format error message clearly for self-healing
                    error_msg = f"Error from {self.func.__name__}:\n{exec_res.get('error', 'Unknown error')}"
                    if "code" in exec_res:
                        error_msg += f"\n\nFailed code:\n{exec_res['code']}"
                    shared["memory"].append(error_msg)
                elif isinstance(exec_res, dict) and "created_variables" in exec_res:
                    # Code execution was successful - format success message with created variables
                    created_vars = exec_res.get("created_variables", [])
                    function_name = exec_res.get("function_name", "")
                    result = exec_res.get("result")

                    # Store the result in globals_dict so it can be returned to the user
                    # Use a predictable name based on the function name
                    if function_name and result is not None:
                        result_var_name = f"{function_name}_result"
                        # Update shared state's globals_dict so it persists
                        if "globals_dict" not in shared:
                            shared["globals_dict"] = {}
                        shared["globals_dict"][result_var_name] = result
                        success_msg = f"Code executed successfully. Function '{function_name}' was created and executed.\nThe result is stored in variable '{result_var_name}' and should be returned to the user using return_object_to_user."
                    else:
                        success_msg = f"Code executed successfully. Created variables: {', '.join(created_vars)}"
                        if function_name:
                            success_msg += f"\nFunction '{function_name}' was created and is now available in globals."
                        if result is not None:
                            success_msg += f"\nResult: {result}"

                    shared["memory"].append(success_msg)
                else:
                    shared["memory"].append(exec_res)

                execution_history = shared.setdefault("execution_history", [])
                execution_history.append(
                    {
                        "tool_name": self.func.__name__,
                        "args": prep_result.get("func_call", {}),
                        "result": format_result_for_history(exec_res),
                        "was_cached": False,
                    }
                )
                if len(execution_history) > 20:
                    shared["execution_history"] = execution_history[-20:]

                is_error = isinstance(exec_res, dict) and "error" in exec_res
                if is_error:
                    # Loop back even for terminal tools so the model can recover.
                    logger.warning(
                        "Tool {} returned an error; looping back to {}",
                        self.func.__name__,
                        self.loopback_name or DECIDE_NODE_ACTION,
                    )
                    return self.loopback_name or DECIDE_NODE_ACTION

                if self.loopback_name is None:
                    # For terminal nodes, store result in shared state and return None
                    # to signal termination to PocketFlow. This prevents PocketFlow from
                    # trying to use the result (e.g., a DataFrame) as a routing action.
                    logger.info(
                        f"Terminal node reached: {self.func.__name__}. "
                        f"Storing result and terminating flow execution."
                    )
                    shared["result"] = exec_res
                    return None

                logger.debug(
                    f"Non-terminal node: {self.func.__name__}. "
                    f"Looping back to: {self.loopback_name}"
                )
                return self.loopback_name

            def __getattr__(self, name):
                """Proxy attribute access to the original function.

                This allows ToolBot to access json_schema and __name__
                from the original function.

                :param name: Attribute name to access
                :return: The attribute value from the wrapped function
                :raises AttributeError: If the attribute doesn't exist
                """
                if name == "func":
                    # Avoid infinite recursion when accessing self.func
                    raise AttributeError(
                        f"'{self.__class__.__name__}' object has no attribute '{name}'"
                    )
                # Proxy to the original function
                return getattr(self.func, name)

            def __call__(self, *args, **kwargs):
                """Make FuncNode callable, proxying to the original function.

                :param args: Positional arguments
                :param kwargs: Keyword arguments
                :return: Result of calling the wrapped function
                """
                return self.func(*args, **kwargs)

        return FuncNode()

    # If called without parentheses
    if func is not None:
        return decorator(func)

    # If called with parentheses
    return decorator


class DecideNode(Node):
    """A PocketFlow Node that decides which tool to execute using ToolBot.

    This node uses ToolBot to analyze the conversation history and decide
    which tool should be executed next based on the user's query.

    :param tools: List of tool functions (decorated with @tool, which handles nodeification)
    :param model_name: The name of the model to use for decision making
    :param system_prompt: System prompt string to use for decision-making
    :param max_iterations: Maximum number of tool calls before forcing termination.
        If None, no limit is enforced. Defaults to None.
    :param completion_kwargs: Additional keyword arguments to pass to the
        completion function of `litellm` (e.g., `api_base`, `api_key`).
    """

    def __init__(
        self,
        tools: List[Callable],
        system_prompt: str,
        model_name: str = "gpt-5.2",
        max_iterations: Optional[int] = None,
        *args,
        **completion_kwargs,
    ):
        super().__init__(*args)

        self.tools = tools
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.completion_kwargs = completion_kwargs

    def prep(self, shared):
        """Prepare the node for execution.

        Increments iteration count and checks if max_iterations has been exceeded.
        If exceeded, sets a flag to force termination via respond_to_user.

        :param shared: Shared state dictionary
        :return: The shared state
        """
        # Initialize iteration_count if not present
        if "iteration_count" not in shared:
            shared["iteration_count"] = 0
            logger.debug("Initialized iteration_count in shared state")

        # Increment iteration count (this tracks how many times we've been to DecideNode)
        shared["iteration_count"] += 1
        current_iteration = shared["iteration_count"]

        logger.debug(
            f"DecideNode prep: iteration_count={current_iteration}, "
            f"max_iterations={self.max_iterations}"
        )

        # Check if we've exceeded max_iterations
        if (
            self.max_iterations is not None
            and shared["iteration_count"] > self.max_iterations
        ):
            # Set flag to force termination
            shared["_force_terminate"] = True
            logger.warning(
                f"Max iterations ({self.max_iterations}) exceeded "
                f"(current: {current_iteration}). "
                f"Forcing termination via respond_to_user."
            )

        return shared

    def exec(self, prep_res):
        """Decide which tool to use based on query.

        Uses ToolBot to analyze the conversation history and select a tool to execute.
        This method is the core decision-making logic of the AgentBot flow.

        **Input format:**
        The `prep_res` dictionary must contain a `"memory"` key with a list of strings
        representing the conversation history. Typically, this includes:
        - User queries
        - Tool execution results
        - Previous decision messages

        Example structure:
        ```python
        prep_res = {
            "memory": [
                "What is the date today?",
                "Chosen Tool: today_date",
                "2024-01-15"
            ]
        }
        ```

        **ToolBot interaction:**
        This method creates a ToolBot instance and passes `prep_res["memory"]` to it.
        ToolBot analyzes the conversation history and returns a list of tool call objects.
        Each tool call object has:
        - `function.name`: The name of the tool to execute (string)
        - `function.arguments`: JSON string containing the tool's arguments

        **Tool selection:**
        Only the first tool call from ToolBot's response is used. If ToolBot returns
        multiple tool calls, subsequent calls are ignored. This is by design, as
        AgentBot executes tools sequentially in a flow graph.

        **Shared state modification:**
        After extracting the tool name and arguments, this method:
        1. Parses the JSON arguments string into a dictionary
        2. Stores the parsed arguments in `prep_res["func_call"]` for the next node
        3. Returns the function name as the routing action/path

        The next node (the selected tool) will receive `prep_res["func_call"]` in its
        `exec` method and can unpack it as `**prep_res["func_call"]` to call the tool.

        **Error handling:**
        - If ToolBot returns no tool calls and no content, raises ``ValueError``.
        - If the tool name is unknown or arguments are not valid JSON, an error
          is appended to memory and ``DECIDE_NODE_ACTION`` is returned so the
          decision node can retry.

        :param prep_res: Prepared result from prep method. Must contain:
            - `"memory"`: List of strings representing conversation history
        :return: The name of the tool to execute (string), used for routing to the
                 corresponding tool node in the flow graph, or ``DECIDE_NODE_ACTION``
                 to retry after an unknown-tool or JSON error
        :raises ValueError: If no tool calls and no content are returned from ToolBot
        """
        # Always create a decision span (matches @tool/@span behaviour).
        current_span = get_current_span()
        if current_span:
            decision_span = current_span.span(
                "decision",
                iteration=prep_res.get("iteration_count", 0),
                model=self.model_name,
            )
        else:
            trace_id = prep_res.get("trace_id")
            decision_span = Span(
                "decision",
                trace_id=trace_id,
                iteration=prep_res.get("iteration_count", 0),
                model=self.model_name,
            )
        with decision_span:
            return self._exec_decision(prep_res, decision_span)

    def _exec_decision(self, prep_res, span_obj: Optional[Span]):
        """Internal method to execute decision logic.

        :param prep_res: Prepared result from prep method
        :param span_obj: Optional span object for logging
        :return: Function name to execute
        """
        # Check if we need to force termination due to max_iterations
        if prep_res.get("_force_terminate", False):
            logger.info(
                f"Force termination flag detected. "
                f"Max iterations ({self.max_iterations}) exceeded. "
                f"Current iteration: {prep_res.get('iteration_count', 'unknown')}"
            )

            # Find respond_to_user tool to force termination
            respond_to_user_tool = None
            for tool in self.tools:
                tool_name = getattr(tool, "func", tool).__name__
                if tool_name == "respond_to_user":
                    respond_to_user_tool = tool
                    break

            if respond_to_user_tool is None:
                # If respond_to_user not found, raise an error
                logger.error(
                    f"Max iterations ({self.max_iterations}) exceeded but "
                    f"respond_to_user tool not found. Cannot force termination."
                )
                raise RuntimeError(
                    f"Max iterations ({self.max_iterations}) exceeded and "
                    f"respond_to_user tool not found. Cannot force termination."
                )

            # Force respond_to_user with a termination message
            prep_res["func_call"] = {
                "response": (
                    f"Maximum iteration limit ({self.max_iterations}) reached. "
                    f"Terminating execution to prevent infinite loop."
                )
            }
            logger.warning(
                f"Forcing respond_to_user due to max_iterations limit ({self.max_iterations}). "
                f"Termination message prepared."
            )
            if span_obj:
                span_obj["forced_termination"] = True
                span_obj.log("forced_termination", reason="max_iterations_exceeded")
            return "respond_to_user"

        from llamabot.bot.toolbot import ToolBot

        # For Ollama models, enhance the system prompt to explicitly require tool calls
        # since they don't support tool_choice='required'
        is_ollama_model = self.model_name.startswith(
            "ollama"
        ) or self.model_name.startswith("ollama_chat")

        if is_ollama_model:
            # Append explicit requirement for tool calls to the system prompt
            tool_requirement_suffix = """

**CRITICAL FOR OLLAMA MODELS**: You MUST ALWAYS select and call a tool. Never return a response without calling a tool. Every user request requires you to select one of the available tools and execute it. This is mandatory - you cannot skip tool selection."""
            enhanced_system_prompt = self.system_prompt + tool_requirement_suffix
            logger.debug(
                f"Enhanced system prompt for Ollama model {self.model_name} "
                f"to explicitly require tool calls"
            )
        else:
            enhanced_system_prompt = self.system_prompt

        bot = ToolBot(
            model_name=self.model_name,
            tools=self.tools,
            system_prompt=enhanced_system_prompt,
            **self.completion_kwargs,
        )
        # Force tool calls - the model must always select a tool
        # Note: Ollama models don't support tool_choice='required', so we use 'auto' instead
        # and rely on the enhanced system prompt to require tool usage
        if is_ollama_model:
            bot.tool_choice = "auto"
            logger.debug(
                f"Using tool_choice='auto' for Ollama model {self.model_name} "
                f"(Ollama doesn't support tool_choice='required')"
            )
        else:
            bot.tool_choice = "required"

        queued_tool_calls = prep_res.get("pending_tool_calls", [])

        if queued_tool_calls:
            next_tool_call = queued_tool_calls.pop(0)
            prep_res["pending_tool_calls"] = queued_tool_calls
            func_name = next_tool_call["name"]
            func_args_json = next_tool_call["arguments"]
            logger.info(
                "DecideNode continuing queued tool call: "
                f"{func_name} ({len(queued_tool_calls)} queued after this)"
            )
        else:
            # Get tool calls from ToolBot
            tool_calls = bot(
                prep_res["memory"],
                execution_history=prep_res.get("execution_history"),
            )

            # Handle case where no tool calls are returned
            if not tool_calls:
                content = getattr(bot, "_last_content", None)
                if content:
                    # Coding-agent termination: the model returned text
                    # without a tool call. This is the model's final answer —
                    # auto-route to respond_to_user instead of crashing.
                    logger.info(
                        "Model returned text without a tool call; "
                        "auto-routing to respond_to_user."
                    )
                    if span_obj:
                        span_obj["auto_terminated"] = True
                        span_obj.log(
                            "auto_terminated",
                            reason="model_returned_text_without_tool_call",
                        )
                    prep_res["func_call"] = {"response": content}
                    return "respond_to_user"
                raise ValueError(
                    f"No tool calls and no content from model: {self.model_name}."
                )

            normalized_tool_calls = [
                {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
                for tool_call in tool_calls
            ]
            next_tool_call = normalized_tool_calls.pop(0)
            prep_res["pending_tool_calls"] = normalized_tool_calls
            func_name = next_tool_call["name"]
            func_args_json = next_tool_call["arguments"]

        return select_tool_route(
            prep_res, func_name, func_args_json, self.tools, span_obj
        )

    async def _exec_decision_async(self, prep_res, span_obj: Optional[Span]):
        """Async counterpart to :meth:`_exec_decision` using :class:`~llamabot.bot.toolbot.AsyncToolBot`.

        :param prep_res: Prepared result from prep method.
        :param span_obj: Optional span object for logging.
        :return: Function name to execute.
        """
        if prep_res.get("_force_terminate", False):
            logger.info(
                f"Force termination flag detected. "
                f"Max iterations ({self.max_iterations}) exceeded. "
                f"Current iteration: {prep_res.get('iteration_count', 'unknown')}"
            )

            respond_to_user_tool = None
            for tool in self.tools:
                tool_name = getattr(tool, "func", tool).__name__
                if tool_name == "respond_to_user":
                    respond_to_user_tool = tool
                    break

            if respond_to_user_tool is None:
                logger.error(
                    f"Max iterations ({self.max_iterations}) exceeded but "
                    f"respond_to_user tool not found. Cannot force termination."
                )
                raise RuntimeError(
                    f"Max iterations ({self.max_iterations}) exceeded and "
                    f"respond_to_user tool not found. Cannot force termination."
                )

            prep_res["func_call"] = {
                "response": (
                    f"Maximum iteration limit ({self.max_iterations}) reached. "
                    f"Terminating execution to prevent infinite loop."
                )
            }
            logger.warning(
                f"Forcing respond_to_user due to max_iterations limit ({self.max_iterations}). "
                f"Termination message prepared."
            )
            if span_obj:
                span_obj["forced_termination"] = True
                span_obj.log("forced_termination", reason="max_iterations_exceeded")
            return "respond_to_user"

        from llamabot.bot.toolbot import AsyncToolBot

        is_ollama_model = self.model_name.startswith(
            "ollama"
        ) or self.model_name.startswith("ollama_chat")

        if is_ollama_model:
            tool_requirement_suffix = """

**CRITICAL FOR OLLAMA MODELS**: You MUST ALWAYS select and call a tool. Never return a response without calling a tool. Every user request requires you to select one of the available tools and execute it. This is mandatory - you cannot skip tool selection."""
            enhanced_system_prompt = self.system_prompt + tool_requirement_suffix
            logger.debug(
                f"Enhanced system prompt for Ollama model {self.model_name} "
                f"to explicitly require tool calls"
            )
        else:
            enhanced_system_prompt = self.system_prompt

        bot = AsyncToolBot(
            model_name=self.model_name,
            tools=self.tools,
            system_prompt=enhanced_system_prompt,
            **self.completion_kwargs,
        )
        if is_ollama_model:
            bot.tool_choice = "auto"
            logger.debug(
                f"Using tool_choice='auto' for Ollama model {self.model_name} "
                f"(Ollama doesn't support tool_choice='required')"
            )
        else:
            bot.tool_choice = "required"

        queued_tool_calls = prep_res.get("pending_tool_calls", [])

        if queued_tool_calls:
            next_tool_call = queued_tool_calls.pop(0)
            prep_res["pending_tool_calls"] = queued_tool_calls
            func_name = next_tool_call["name"]
            func_args_json = next_tool_call["arguments"]
            logger.info(
                "DecideNode continuing queued tool call: "
                f"{func_name} ({len(queued_tool_calls)} queued after this)"
            )
        else:
            tool_calls = await bot(
                prep_res["memory"],
                execution_history=prep_res.get("execution_history"),
            )

            if not tool_calls:
                content = getattr(bot, "_last_content", None)
                if content:
                    logger.info(
                        "Model returned text without a tool call; "
                        "auto-routing to respond_to_user."
                    )
                    if span_obj:
                        span_obj["auto_terminated"] = True
                        span_obj.log(
                            "auto_terminated",
                            reason="model_returned_text_without_tool_call",
                        )
                    prep_res["func_call"] = {"response": content}
                    return "respond_to_user"
                raise ValueError(
                    f"No tool calls and no content from model: {self.model_name}."
                )

            normalized_tool_calls = [
                {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
                for tool_call in tool_calls
            ]
            next_tool_call = normalized_tool_calls.pop(0)
            prep_res["pending_tool_calls"] = normalized_tool_calls
            func_name = next_tool_call["name"]
            func_args_json = next_tool_call["arguments"]

        return select_tool_route(
            prep_res, func_name, func_args_json, self.tools, span_obj
        )

    async def aexec(self, prep_res):
        """Async decision step: same routing as :meth:`exec` but awaits :meth:`_exec_decision_async`.

        :param prep_res: Output from :meth:`prep`.
        :return: Tool name for PocketFlow routing.
        """
        # Always create a decision span (matches @tool/@span behaviour).
        current_span = get_current_span()
        if current_span:
            decision_span = current_span.span(
                "decision",
                iteration=prep_res.get("iteration_count", 0),
                model=self.model_name,
            )
            with decision_span:
                return await self._exec_decision_async(prep_res, decision_span)
        trace_id = prep_res.get("trace_id")
        decision_span = Span(
            "decision",
            trace_id=trace_id,
            iteration=prep_res.get("iteration_count", 0),
            model=self.model_name,
        )
        with decision_span:
            return await self._exec_decision_async(prep_res, decision_span)

    def post(self, shared, prep_res, exec_res):
        """Post-process the execution result.

        :param shared: Shared state dictionary
        :param prep_res: Prepared result from prep method
        :param exec_res: Execution result (tool name)
        :return: The tool name to route to
        """
        if prep_res.pop("retry_decision", False):
            return exec_res
        shared["memory"].append(f"Chosen Tool: {exec_res}")
        return exec_res
