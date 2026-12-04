# Responses-only models — Low-Level Design

**Created**: 2026-12-04

**Last updated**: 2026-12-04

**HLD Link**: [../../high-level-design.md](../../high-level-design.md)

## Requirements (EARS)

- [responses-api-EARS.md](./responses-api-EARS.md) — routing prefixes, temperature, structured-output gate.

## Overview

LlamaBot talks to providers only through LiteLLM `completion` / `acompletion`.
Some Copilot and OpenAI models are **Responses-only** (`/v1/responses`). Apps
such as canvas-chat previously rewrote those ids to `responses/<id>` and
monkeypatched LlamaBot because:

1. `StructuredBot` called `get_supported_openai_params(model="responses/...")`
   and `supports_response_schema` on the prefixed name, which LiteLLM 1.82.x
   does not resolve, then raised `ValueError` (or `TypeError` when params was
   `None`).
2. `completion_kwargs_for_messages` always sent `temperature`, which Responses
   reasoning models reject.

This feature keeps LiteLLM's own routing. LlamaBot does not call
`litellm.responses()` (different return shape) and does not speak HTTP.

## Module

| Symbol | Module |
| ------ | ------ |
| Capability helpers | `llamabot.bot.model_capabilities` |
| Kwargs builder | `completion_kwargs_for_messages` in `llamabot.bot.simplebot` |
| Structured gate | `StructuredBot.__init__` in `llamabot.bot.structuredbot` |

## Routing

- **`responses/<id>`** and **`openai/responses/<id>`** are passed to LiteLLM.
  When the name starts with `responses/` and `custom_llm_provider` is unset,
  LlamaBot sets `custom_llm_provider="openai"` so LiteLLM 1.82.x can resolve
  the prefix.
- **`github_copilot/<id>`** is passed through unchanged so native Copilot
  auth stays with LiteLLM.
- **`api="responses"`** in bot `completion_kwargs` is rewritten with
  `responses_model_name` and stripped before the LiteLLM call.

Capability lookups strip routing prefixes and try `github_copilot/<id>` before
the bare OpenAI id so Copilot Responses-only catalog rows win after an app
rewrites `github_copilot/gpt-6-luna` to `responses/gpt-6-luna`.

`get_supported_openai_params` is never called with a `github_copilot/` name:
LiteLLM 1.82.x may start GitHub OAuth device-flow from that helper.

## Temperature

`temperature` is omitted when `model_is_responses_only` is true (catalog
`mode == "responses"` with no `/v1/chat/completions` endpoint, or endpoints
that include `/responses` and not chat completions). Chat models including
`github_copilot/gpt-4o` and `gpt-5.2` keep temperature.

## Structured output

`model_supports_structured_output` is true when any lookup name has
`supports_response_schema`, when the name contains `ollama_chat`, or when
LiteLLM reports `response_format` plus schema support for a non-Copilot name.
`StructuredBot` still sends the Pydantic class as `response_format`; LiteLLM
maps that onto the Responses JSON-schema field.

Unknown models still raise `ValueError` (never `TypeError` from `None`
params).

## Related Documents

- [High-Level Design](../../high-level-design.md)
- [SimpleBot LLD](../simplebot/LLD.md)
- [StructuredBot LLD](../structuredbot/LLD.md)
- [responses-api-EARS](./responses-api-EARS.md)
