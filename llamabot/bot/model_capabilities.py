"""LiteLLM model capability helpers for chat and Responses-only models.

LlamaBot always calls ``litellm.completion`` / ``acompletion`` so the return
shape stays a chat ``ModelResponse``. LiteLLM routes ``responses/<id>`` and
``openai/responses/<id>`` through the Responses API internally.

This module resolves those routing prefixes (and GitHub Copilot catalog rows)
for capability checks without calling LiteLLM helpers that trigger Copilot
OAuth device-flow as a side effect of ``get_supported_openai_params``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llamabot.config import configured_litellm

RESPONSES_API_VALUE = "responses"
OPENAI_RESPONSES_PREFIX = "openai/responses/"
RESPONSES_PREFIX = "responses/"
GITHUB_COPILOT_PREFIX = "github_copilot/"


# @spec CORE-RESP-001
def strip_responses_routing_prefix(model_name: str) -> str:
    """Return the underlying model id with LiteLLM Responses routing prefixes removed.

    :param model_name: LiteLLM model string, possibly with a ``responses/`` prefix.
    :return: The model id used for catalog and capability lookups.
    """
    if model_name.startswith(OPENAI_RESPONSES_PREFIX):
        return model_name[len(OPENAI_RESPONSES_PREFIX) :]
    if model_name.startswith(RESPONSES_PREFIX):
        return model_name[len(RESPONSES_PREFIX) :]
    return model_name


# @spec CORE-RESP-002
def responses_model_name(model_name: str) -> str:
    """Return a LiteLLM model string that routes through the Responses API.

    Bare ids become ``responses/<id>``. GitHub Copilot ids drop the provider
    prefix so LiteLLM's chat-to-Responses bridge can run against an
    OpenAI-compatible endpoint (the canvas-chat Copilot pattern).

    :param model_name: Original LiteLLM model string.
    :return: A model string LiteLLM will send to ``/v1/responses``.
    """
    if model_name.startswith((OPENAI_RESPONSES_PREFIX, RESPONSES_PREFIX)):
        return model_name
    if model_name.startswith(GITHUB_COPILOT_PREFIX):
        return f"{RESPONSES_PREFIX}{model_name[len(GITHUB_COPILOT_PREFIX) :]}"
    return f"{RESPONSES_PREFIX}{model_name}"


def effective_completion_model(
    model_name: str, completion_kwargs: Mapping[str, Any] | None = None
) -> str:
    """Return the model string that will be sent to LiteLLM.

    When ``api="responses"`` is present in completion kwargs, the model is
    rewritten with :func:`responses_model_name`. Otherwise the original name
    is returned.

    :param model_name: Bot ``model_name``.
    :param completion_kwargs: Extra kwargs passed to LiteLLM, possibly including
        ``api``.
    :return: Model string for the completion call.
    """
    kwargs = completion_kwargs or {}
    if kwargs.get("api") == RESPONSES_API_VALUE:
        return responses_model_name(model_name)
    return model_name


def capability_lookup_names(model_name: str) -> list[str]:
    """Return catalog keys to try, most specific first.

    ``responses/<id>`` prefers ``github_copilot/<id>`` over the bare OpenAI
    id so Copilot Responses-only metadata wins after an app rewrites the
    model string.

    :param model_name: LiteLLM model string.
    :return: Unique catalog keys in lookup order.
    """
    names: list[str] = []
    stripped = strip_responses_routing_prefix(model_name)
    candidates = [model_name]
    if stripped != model_name:
        if "/" not in stripped:
            candidates.append(f"{GITHUB_COPILOT_PREFIX}{stripped}")
        candidates.append(stripped)
    elif model_name.startswith(GITHUB_COPILOT_PREFIX):
        candidates.append(model_name[len(GITHUB_COPILOT_PREFIX) :])
    for candidate in candidates:
        if candidate and candidate not in names:
            names.append(candidate)
    return names


def model_cost_info(model_name: str) -> dict[str, Any]:
    """Return the first matching LiteLLM ``model_cost`` row for ``model_name``.

    :param model_name: LiteLLM model string.
    :return: Catalog metadata dict, or an empty dict when nothing matches.
    """
    litellm = configured_litellm()
    cost = getattr(litellm, "model_cost", None) or {}
    for key in capability_lookup_names(model_name):
        info = cost.get(key)
        if isinstance(info, dict):
            return info
    return {}


def model_is_responses_only(model_name: str) -> bool:
    """Return whether the model is served only by the Responses API.

    A model is Responses-only when its catalog ``mode`` is ``responses`` with
    no chat-completions endpoint, or when advertised endpoints include
    ``/responses`` and do not include ``/chat/completions``.

    :param model_name: LiteLLM model string.
    :return: ``True`` when chat completions are not a supported endpoint.
    """
    info = model_cost_info(model_name)
    if not info:
        return False
    endpoints = info.get("supported_endpoints") or []
    if not isinstance(endpoints, list):
        endpoints = []
    has_chat = any(
        str(endpoint).endswith("/chat/completions") for endpoint in endpoints
    )
    has_responses = any(str(endpoint).endswith("/responses") for endpoint in endpoints)
    if info.get("mode") == RESPONSES_API_VALUE and not has_chat:
        return True
    return bool(endpoints) and has_responses and not has_chat


# @spec CORE-RESP-010, CORE-RESP-011
def model_supports_temperature(model_name: str) -> bool:
    """Return whether ``temperature`` should be sent for this model.

    Responses-only models (including Copilot reasoning models rewritten to
    ``responses/<id>``) reject ``temperature``. Chat models that list
    ``temperature`` in LiteLLM's supported OpenAI params keep it.

    :param model_name: LiteLLM model string, possibly after ``api="responses"``.
    :return: ``True`` when temperature should be included in completion kwargs.
    """
    if model_is_responses_only(model_name):
        return False
    if model_name.startswith(GITHUB_COPILOT_PREFIX):
        return True
    lookup = strip_responses_routing_prefix(model_name)
    if lookup.startswith(GITHUB_COPILOT_PREFIX):
        return True
    params = supported_openai_params(lookup)
    if params is None:
        return True
    return "temperature" in params


# @spec CORE-RESP-020, CORE-RESP-021, CORE-RESP-030
def model_supports_structured_output(model_name: str) -> bool:
    """Return whether StructuredBot can request JSON-schema output.

    Catalog ``supports_response_schema`` is checked across
    :func:`capability_lookup_names`. ``ollama_chat`` models are treated as
    capable. LiteLLM ``get_supported_openai_params`` /
    ``supports_response_schema`` are used only for non-Copilot names.

    :param model_name: LiteLLM model string.
    :return: ``True`` when structured JSON schema output is supported.
    """
    if "ollama_chat" in model_name:
        return True

    litellm = configured_litellm()
    cost = getattr(litellm, "model_cost", None) or {}
    for key in capability_lookup_names(model_name):
        info = cost.get(key)
        if isinstance(info, dict) and info.get("supports_response_schema") is True:
            return True

    lookup = strip_responses_routing_prefix(model_name)
    if lookup.startswith(GITHUB_COPILOT_PREFIX):
        return False

    params = supported_openai_params(lookup)
    if not params or "response_format" not in params:
        return False
    return bool(supports_response_schema(lookup))


def supported_openai_params(model_name: str) -> list[str] | None:
    """Return LiteLLM's supported OpenAI params, or ``None`` if unknown.

    GitHub Copilot model ids are never passed through: LiteLLM 1.82.x may
    start an OAuth device-flow from ``get_supported_openai_params``.

    :param model_name: LiteLLM model string without a Copilot provider prefix.
    :return: Param name list, or ``None`` when LiteLLM cannot map the model.
    """
    if model_name.startswith(GITHUB_COPILOT_PREFIX):
        return None
    litellm = configured_litellm()
    try:
        params = litellm.get_supported_openai_params(model=model_name)
    except Exception:
        return None
    if params is None:
        return None
    return list(params)


def supports_response_schema(model_name: str) -> bool:
    """Return LiteLLM ``supports_response_schema`` for a non-Copilot model.

    :param model_name: LiteLLM model string without a Copilot provider prefix.
    :return: ``True`` when LiteLLM reports JSON schema support.
    """
    if model_name.startswith(GITHUB_COPILOT_PREFIX):
        return False
    litellm = configured_litellm()
    try:
        return bool(litellm.supports_response_schema(model=model_name))
    except Exception:
        return False
