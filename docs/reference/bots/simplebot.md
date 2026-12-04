# SimpleBot API Reference

SimpleBot is a stateless or stateful chatbot that can be primed with a system prompt and used for general-purpose conversations.

## Class Definition

```python
class SimpleBot:
    """Simple Bot that is primed with a system prompt, accepts a human message,
    and sends back a single response.

    This bot does not retain chat history by default, but can be configured
    to do so by passing in a chat memory component.
    """
```

## Constructor

```python
def __init__(
    self,
    system_prompt: str,
    temperature: float = 0.0,
    memory: Optional[AbstractDocumentStore] = None,
    model_name: str = default_language_model(),
    stream_target: str = "stdout",
    json_mode: bool = False,
    api_key: Optional[str] = None,
    mock_response: Optional[str] = None,
    **completion_kwargs,
)
```

### Parameters

- **system_prompt** (`str`): The system prompt to use for the bot. This defines the bot's behavior and personality.

- **temperature** (`float`, default: `0.0`): The model temperature to use. Controls randomness in responses. Range: 0.0 (deterministic) to 2.0 (more creative). See [OpenAI's temperature documentation](https://platform.openai.com/docs/api-reference/completions/create#completions/create-temperature) for more information.

- **memory** (`Optional[AbstractDocumentStore]`, default: `None`): An optional chat memory component to use. If provided, the bot will retain chat history. For conversational memory, use `ChatMemory` (e.g., `lmb.ChatMemory()`). For RAG/document retrieval, use an `AbstractDocumentStore` (such as `BM25DocStore` or `LanceDBDocStore`).

- **model_name** (`str`, default: `default_language_model()`): The name of the model to use. Supports all models from LiteLLM. Examples: `"gpt-5.2"`, `"ollama_chat/llama2:13b"`, `"anthropic/claude-3-5-sonnet"`.

- **stream_target** (`str`, default: `"stdout"`): The target to stream the response to. Should be one of `"stdout"`, `"panel"`, `"api"`, or `"none"`. For **async** HTTP servers (FastAPI, SSE), use [`AsyncSimpleBot`](../streaming_async.md) from `llamabot` instead of `"api"` with `__call__`, which returns a synchronous generator.

- **json_mode** (`bool`, default: `False`): Whether to enable JSON mode for structured output. Note: This does not guarantee schema validation (use `StructuredBot` for that).

- **api_key** (`Optional[str]`, default: `None`): The API key to use. If not provided, will use environment variables (e.g., `OPENAI_API_KEY`).

- **mock_response** (`Optional[str]`, default: `None`): A mock response to use, for testing purposes only.

- **completion_kwargs**: Additional keyword arguments to pass to the completion function of `litellm`. See [LiteLLM documentation](https://docs.litellm.ai/) for available options. Pass `api="responses"` to route through LiteLLM's Responses API bridge (`responses/<id>`). That flag is not forwarded to LiteLLM. See [Responses-only models](../../how-to/responses-api-models.md).

### Special Cases

- For `o1-preview` and `o1-mini` models, the system prompt is automatically converted to a human message (as required by these models).

## Methods

### `__call__`

```python
def __call__(
    self,
    *messages: Union[str, BaseMessage, list[Union[str, BaseMessage]], Callable],
) -> AIMessage
```

Process messages and return an AI response.

#### Parameters

- **messages**: One or more messages to process. Can be:
  - Strings (converted to `HumanMessage`)
  - `BaseMessage` objects (`HumanMessage`, `AIMessage`, `SystemMessage`)
  - Lists of messages
  - Callable functions that return strings

#### Returns

- **AIMessage**: The AI's response message containing:
  - `content`: The response text
  - `role`: `"assistant"`
  - Additional metadata

#### Example

```python
import llamabot as lmb

bot = lmb.SimpleBot("You are a helpful assistant.")

# Single string message
response = bot("Hello!")
print(response.content)

# Multiple messages
response = bot("What is Python?", "Tell me more about it.")

# Using message objects
from llamabot.components.messages import HumanMessage
response = bot(HumanMessage(content="Hello!"))
```

### Async usage: `AsyncSimpleBot`

`SimpleBot` does not define `stream_async`. For async token streaming or `await` completion, construct
[`AsyncSimpleBot`](../streaming_async.md) with the same parameters: it shares `compose_messages_for_human_messages`
and uses `stream_tokens_for_messages` under the hood.

## Attributes

- **system_prompt** (`SystemMessage`): The system prompt message
- **model_name** (`str`): The model name being used
- **temperature** (`float`): The temperature setting
- **memory** (`Optional[AbstractDocumentStore]`): The memory component (if any)
- **stream_target** (`str`): The streaming target
- **json_mode** (`bool`): Whether JSON mode is enabled

## Usage Examples

### Basic Usage

```python
import llamabot as lmb

bot = lmb.SimpleBot(
    system_prompt="You are a helpful assistant.",
    model_name="gpt-5.2"
)

response = bot("What is machine learning?")
print(response.content)
```

### With Chat Memory

```python
import llamabot as lmb

# Linear memory (fast, no LLM calls)
memory = lmb.ChatMemory()

# Or threaded memory (intelligent conversation threading)
memory = lmb.ChatMemory.threaded(model="gpt-5.2")

bot = lmb.SimpleBot(
    system_prompt="You are a helpful assistant.",
    memory=memory,
    model_name="gpt-5.2"
)

# Bot remembers previous conversations
response1 = bot("My name is Alice.")
response2 = bot("What's my name?")  # Bot remembers!
```

### With Custom Model

```python
import llamabot as lmb

# Using Ollama local model
bot = lmb.SimpleBot(
    system_prompt="You are a helpful assistant.",
    model_name="ollama_chat/llama2:13b"
)

# Using Anthropic Claude
bot = lmb.SimpleBot(
    system_prompt="You are a helpful assistant.",
    model_name="anthropic/claude-3-5-sonnet"
)
```

### Streaming to Panel

```python
import llamabot as lmb

bot = lmb.SimpleBot(
    system_prompt="You are a helpful assistant.",
    stream_target="panel",
    model_name="gpt-5.2"
)

response = bot("Tell me a long story.")
```

## Related Classes

- **ToolBot**: Extends SimpleBot with tool execution capabilities
- **QueryBot**: Extends SimpleBot with document retrieval
- **StructuredBot**: Extends SimpleBot with Pydantic validation
- **AgentBot**: Uses SimpleBot internally for decision-making

## See Also

- [Async streaming reference](../streaming_async.md)
- [SSE streaming reference](../sse.md)
- [SimpleBot Tutorial](../../tutorials/simplebot.md)
- [Which Bot Should I Use?](../../getting-started/which-bot.md)
- [Chat Memory Component](../components/chat_memory.md)
