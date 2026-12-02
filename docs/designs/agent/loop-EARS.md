# `llamabot.agent` loop — EARS

**Parent LLD**: [./LLD.md](./LLD.md)

## Transcript

- [x] **AGEN-LOOP-001**: The system shall keep the agent transcript as a list of LiteLLM chat-message dictionaries with roles `system`, `user`, `assistant`, and `tool`, including assistant `tool_calls` and tool `tool_call_id` fields, rather than a list of strings.

- [x] **AGEN-LOOP-002**: When `Agent` is constructed with a non-empty `system_prompt` and the supplied `messages` list has no `system` role message, the system shall insert a `system` message at the start of the transcript.

- [x] **AGEN-LOOP-003**: When `Agent.run` is called with a `user_message` string, the system shall append a `user` message with that content before the first LLM call of the turn.

## LLM call

- [x] **AGEN-LOOP-010**: When the agent loop calls LiteLLM, the system shall pass `tool_choice="auto"` together with JSON schemas taken from each registered `@tool` callable’s `json_schema` attribute.

- [x] **AGEN-LOOP-011**: When an assistant message contains no tool calls, the system shall end the turn without requiring a terminal respond tool.

- [x] **AGEN-LOOP-012**: Where `transform_messages` is set, the system shall apply it to the transcript to produce the message list sent to LiteLLM, without requiring that hook to mutate `Agent.messages`.

## Tools

- [x] **AGEN-LOOP-020**: When one assistant message includes multiple tool calls, the system shall execute those calls concurrently with asyncio and shall append the corresponding `tool` messages in the same order as the assistant `tool_calls` list.

- [x] **AGEN-LOOP-021**: If a tool raises an exception, then the system shall append a tool-result error message for that `tool_call_id` and shall continue the loop.

- [x] **AGEN-LOOP-022**: If tool-call arguments are not valid JSON, then the system shall append a tool-result error message for that `tool_call_id` and shall continue the loop.

- [x] **AGEN-LOOP-023**: If a tool name is not in the registered tool map, then the system shall append a tool-result error message for that `tool_call_id` and shall continue the loop.

- [x] **AGEN-LOOP-024**: While `max_steps` LLM calls have been made without an assistant message that has no tool calls, the system shall stop, emit an `Error` event, and end the turn with reason `max_steps`.

## Retries, usage, cache

- [x] **AGEN-LOOP-030**: If a LiteLLM call fails with a transient error (rate limit, timeout, connection failure, or HTTP 408/429/5xx), then the system shall retry with exponential backoff up to `max_retries` additional attempts.

- [x] **AGEN-LOOP-031**: After each successful LLM response, the system shall emit a `Usage` event whose token counts come from `response.usage` and whose cost comes from `litellm.completion_cost`, including cumulative totals for the turn.

- [x] **AGEN-LOOP-032**: Where the model name identifies an Anthropic model, the system shall add `cache_control` breakpoints on the system prompt and the latest message of the **outgoing** request only.

## Events, streaming, cancellation

- [x] **AGEN-LOOP-040**: The system shall expose `Agent.run` as an async iterator of typed events covering turn start, assistant text delta, assistant message, tool call start, tool result, usage, error, and turn end.

- [x] **AGEN-LOOP-041**: Where streaming is enabled and LiteLLM yields text deltas, the system shall emit `AssistantTextDelta` events for those deltas before the assembled `AssistantMessage`.

- [x] **AGEN-LOOP-042**: When a running turn is cancelled via `cancel_event` or `asyncio.CancelledError`, the system shall leave a transcript in which every committed assistant `tool_calls` entry has a matching `tool` message, and shall emit `TurnEnd` with reason `cancelled`.

## Related Documents

- [Agent loop LLD](./LLD.md)
- [High-Level Design](../../high-level-design.md)
