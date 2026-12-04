# Responses-only models — EARS

**Parent LLD**: [./LLD.md](./LLD.md)

## Routing

- [x] **CORE-RESP-001**: Where `model_name` starts with `openai/responses/` or `responses/`, the system shall strip that prefix for capability catalog lookups and shall pass the original (or `api="responses"`-rewritten) name to LiteLLM `completion` / `acompletion`.

- [x] **CORE-RESP-002**: Where bot completion kwargs include `api="responses"`, the system shall rewrite the model with `responses_model_name` and shall not forward `api` to LiteLLM.

- [x] **CORE-RESP-003**: Where the completion model starts with `responses/` and `custom_llm_provider` is unset, the system shall set `custom_llm_provider` to `openai`.

## Temperature

- [x] **CORE-RESP-010**: Where the resolved catalog row is Responses-only, `completion_kwargs_for_messages` shall omit `temperature`.

- [x] **CORE-RESP-011**: Where the model is a chat model such as `github_copilot/gpt-4o` or `gpt-5.2`, `completion_kwargs_for_messages` shall include the bot's configured `temperature`.

## Structured output

- [x] **CORE-RESP-020**: Where `responses/<id>` or `github_copilot/<id>` has `supports_response_schema` on a catalog lookup name, `StructuredBot.__init__` shall not raise for lack of structured-output support.

- [x] **CORE-RESP-021**: Where the model does not support structured output, `StructuredBot.__init__` shall raise `ValueError` and shall not raise `TypeError` when LiteLLM returns `None` for supported params.

- [x] **CORE-RESP-022**: Where `json_mode` is true, `completion_kwargs_for_messages` shall pass the bot's Pydantic model as `response_format` for Responses-routed models.

## Copilot safety

- [x] **CORE-RESP-030**: The system shall not call LiteLLM `get_supported_openai_params` with a `github_copilot/` model name.

## Verification

| ID | Tests / code |
| --- | --- |
| CORE-RESP-001–003 | `tests/bot/test_model_capabilities.py` |
| CORE-RESP-010–011 | `tests/bot/test_model_capabilities.py` (temperature omit / preserve) |
| CORE-RESP-020–022 | `tests/bot/test_model_capabilities.py` (StructuredBot init and `response_format`) |
| CORE-RESP-030 | `test_github_copilot_capability_lookup_does_not_call_openai_params` |

## Related Documents

- [Responses-only models LLD](./LLD.md)
- [SimpleBot LLD](../simplebot/LLD.md)
- [StructuredBot LLD](../structuredbot/LLD.md)
- [High-Level Design](../../high-level-design.md)
