"""Tests for Responses API model routing and capability helpers."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from llamabot.bot.simplebot import (
    AsyncSimpleBot,
    SimpleBot,
    completion_kwargs_for_messages,
    make_async_response,
    make_response,
)
from llamabot.bot.structuredbot import AsyncStructuredBot, StructuredBot
from llamabot.components.messages import HumanMessage, SystemMessage


class ItemSchema(BaseModel):
    """Minimal schema for structured-output tests."""

    value: str


RESPONSES_ONLY_COPILOT = {
    "mode": "responses",
    "supported_endpoints": ["/v1/responses"],
    "supports_response_schema": True,
    "supports_reasoning": True,
    "litellm_provider": "github_copilot",
}

CHAT_COPILOT = {
    "mode": "chat",
    "supported_endpoints": ["/v1/chat/completions"],
    "supports_response_schema": True,
    "supports_reasoning": None,
    "litellm_provider": "github_copilot",
}


@pytest.fixture
def copilot_model_cost(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install Copilot catalog rows used by canvas-chat-style Responses models.

    :param monkeypatch: Pytest monkeypatch fixture.
    :return: The patched model-cost mapping.
    """
    import litellm

    cost = dict(litellm.model_cost)
    cost["github_copilot/gpt-6-luna"] = dict(RESPONSES_ONLY_COPILOT)
    cost["github_copilot/mai-code-2"] = dict(RESPONSES_ONLY_COPILOT)
    cost["github_copilot/gpt-4o"] = dict(CHAT_COPILOT)
    monkeypatch.setattr(litellm, "model_cost", cost)
    return cost


# @spec CORE-RESP-001
def test_strip_responses_routing_prefix() -> None:
    """Responses routing prefixes resolve to the underlying model id."""
    from llamabot.bot.model_capabilities import strip_responses_routing_prefix

    assert strip_responses_routing_prefix("gpt-4o") == "gpt-4o"
    assert strip_responses_routing_prefix("responses/gpt-6-luna") == "gpt-6-luna"
    assert strip_responses_routing_prefix("openai/responses/gpt-6-luna") == "gpt-6-luna"
    assert (
        strip_responses_routing_prefix("github_copilot/gpt-6-luna")
        == "github_copilot/gpt-6-luna"
    )


def test_responses_model_name_prefixes_bare_and_copilot_ids() -> None:
    """api=responses rewrites Copilot and bare ids to LiteLLM's responses/ form."""
    from llamabot.bot.model_capabilities import responses_model_name

    assert responses_model_name("gpt-6-luna") == "responses/gpt-6-luna"
    assert responses_model_name("github_copilot/gpt-6-luna") == "responses/gpt-6-luna"
    assert responses_model_name("responses/gpt-6-luna") == "responses/gpt-6-luna"
    assert (
        responses_model_name("openai/responses/gpt-6-luna")
        == "openai/responses/gpt-6-luna"
    )


def test_model_is_responses_only(copilot_model_cost: dict[str, Any]) -> None:
    """Responses-only Copilot models are detected from cost-map metadata."""
    from llamabot.bot.model_capabilities import model_is_responses_only

    assert model_is_responses_only("github_copilot/gpt-6-luna") is True
    assert model_is_responses_only("responses/gpt-6-luna") is True
    assert model_is_responses_only("github_copilot/gpt-4o") is False
    assert model_is_responses_only("gpt-4o") is False


def test_model_supports_temperature_omits_responses_only(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Responses-only reasoning models omit temperature; chat models keep it."""
    from llamabot.bot.model_capabilities import model_supports_temperature

    assert model_supports_temperature("github_copilot/gpt-6-luna") is False
    assert model_supports_temperature("responses/gpt-6-luna") is False
    assert model_supports_temperature("github_copilot/mai-code-2") is False
    assert model_supports_temperature("github_copilot/gpt-4o") is True
    assert model_supports_temperature("gpt-4o") is True
    assert model_supports_temperature("gpt-5.2") is True


def test_model_supports_structured_output_for_responses_prefix(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Structured output looks up the underlying model, not the responses/ prefix."""
    from llamabot.bot.model_capabilities import model_supports_structured_output

    assert model_supports_structured_output("responses/gpt-6-luna") is True
    assert model_supports_structured_output("openai/responses/gpt-6-luna") is True
    assert model_supports_structured_output("github_copilot/gpt-6-luna") is True
    assert model_supports_structured_output("github_copilot/gpt-4o") is True
    assert model_supports_structured_output("gpt-5.2") is True
    assert model_supports_structured_output("ollama_chat/gemma2:2b") is True
    assert (
        model_supports_structured_output("definitely-not-a-real-llamabot-model")
        is False
    )


# @spec CORE-RESP-010
def test_completion_kwargs_omit_temperature_for_responses_only(
    copilot_model_cost: dict[str, Any],
) -> None:
    """completion_kwargs_for_messages drops temperature for Responses-only models."""
    bot = SimpleBot(
        "system text",
        model_name="responses/gpt-6-luna",
        temperature=0.5,
        stream_target="none",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["model"] == "responses/gpt-6-luna"
    assert kwargs["custom_llm_provider"] == "openai"
    assert "temperature" not in kwargs


def test_completion_kwargs_omit_temperature_for_github_copilot_responses_only(
    copilot_model_cost: dict[str, Any],
) -> None:
    """github_copilot Responses-only models also omit temperature."""
    bot = SimpleBot(
        "system text",
        model_name="github_copilot/gpt-6-luna",
        temperature=0.5,
        stream_target="none",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["model"] == "github_copilot/gpt-6-luna"
    assert "temperature" not in kwargs


# @spec CORE-RESP-011
def test_completion_kwargs_preserve_temperature_for_copilot_chat(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Chat-capable Copilot models keep the configured temperature."""
    bot = SimpleBot(
        "system text",
        model_name="github_copilot/gpt-4o",
        temperature=0.5,
        stream_target="none",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["temperature"] == 0.5
    assert kwargs["model"] == "github_copilot/gpt-4o"


def test_completion_kwargs_preserve_temperature_for_regular_models() -> None:
    """Regular chat models keep temperature unchanged."""
    bot = SimpleBot(
        "system text",
        model_name="gpt-5.2",
        temperature=0.0,
        stream_target="none",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["temperature"] == 0.0
    assert kwargs["model"] == "gpt-5.2"
    assert "custom_llm_provider" not in kwargs


def test_api_responses_rewrites_model_and_is_not_forwarded(
    copilot_model_cost: dict[str, Any],
) -> None:
    """api='responses' prefixes the model and is not sent to LiteLLM."""
    bot = SimpleBot(
        "system text",
        model_name="github_copilot/gpt-6-luna",
        temperature=0.5,
        stream_target="none",
        api="responses",
        custom_llm_provider="openai",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["model"] == "responses/gpt-6-luna"
    assert "api" not in kwargs
    assert kwargs["custom_llm_provider"] == "openai"
    assert "temperature" not in kwargs


def test_api_responses_preserves_provider_kwargs(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Canvas-chat-style extra kwargs pass through after api='responses' is stripped."""
    extra_headers = {"Editor-Version": "canvas-chat/1.0"}
    bot = SimpleBot(
        "system text",
        model_name="github_copilot/gpt-6-luna",
        temperature=0.5,
        stream_target="none",
        api="responses",
        custom_llm_provider="openai",
        extra_headers=extra_headers,
        base_url="https://api.githubcopilot.com",
    )
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="Hello")], stream=False
    )

    assert kwargs["model"] == "responses/gpt-6-luna"
    assert "api" not in kwargs
    assert kwargs["custom_llm_provider"] == "openai"
    assert kwargs["extra_headers"] == extra_headers
    assert kwargs["base_url"] == "https://api.githubcopilot.com"
    assert "temperature" not in kwargs


def test_structuredbot_api_responses_rewrites_capability_check(
    copilot_model_cost: dict[str, Any],
) -> None:
    """StructuredBot accepts github_copilot ids when api='responses' is set."""
    bot = StructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="github_copilot/gpt-6-luna",
        stream_target="none",
        api="responses",
    )

    assert bot.model_name == "github_copilot/gpt-6-luna"
    kwargs = completion_kwargs_for_messages(
        bot, [HumanMessage(content="give me data")], stream=False
    )
    assert kwargs["model"] == "responses/gpt-6-luna"
    assert kwargs["response_format"] is ItemSchema
    assert "api" not in kwargs


# @spec CORE-RESP-020
def test_structuredbot_accepts_responses_prefix(
    copilot_model_cost: dict[str, Any],
) -> None:
    """StructuredBot can be constructed with a responses/gpt-6-luna-style model."""
    bot = StructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="responses/gpt-6-luna",
        stream_target="none",
    )

    assert bot.model_name == "responses/gpt-6-luna"
    assert bot.json_mode is True


def test_structuredbot_accepts_github_copilot_responses_only(
    copilot_model_cost: dict[str, Any],
) -> None:
    """StructuredBot accepts github_copilot Responses-only models."""
    bot = StructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="github_copilot/gpt-6-luna",
        stream_target="none",
    )

    assert bot.model_name == "github_copilot/gpt-6-luna"


def test_structuredbot_accepts_github_copilot_chat_model(
    copilot_model_cost: dict[str, Any],
) -> None:
    """StructuredBot accepts chat Copilot models such as github_copilot/gpt-4o."""
    bot = StructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="github_copilot/gpt-4o",
        stream_target="none",
    )

    assert bot.model_name == "github_copilot/gpt-4o"


# @spec CORE-RESP-021
def test_structuredbot_rejects_unknown_model() -> None:
    """Models that truly lack structured output still raise ValueError."""
    with pytest.raises(ValueError, match="does not support structured responses"):
        StructuredBot(
            system_prompt="Return JSON matching the schema.",
            pydantic_model=ItemSchema,
            model_name="definitely-not-a-real-llamabot-model",
            stream_target="none",
        )


def test_structuredbot_none_params_does_not_typeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A None supported-params list must not crash StructuredBot with TypeError."""
    import litellm

    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **_: None)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda **_: False)

    with pytest.raises(ValueError, match="does not support structured responses"):
        StructuredBot(
            system_prompt="Return JSON matching the schema.",
            pydantic_model=ItemSchema,
            model_name="unknown-provider/unknown-model",
            stream_target="none",
        )


@patch("litellm.completion")
def test_simplebot_make_response_responses_prefix(
    mock_completion: MagicMock, copilot_model_cost: dict[str, Any]
) -> None:
    """Sync SimpleBot completions pass responses/ models through to LiteLLM."""
    mock_completion.return_value = "Mock response"
    bot = SimpleBot(
        system_prompt="Test prompt",
        model_name="responses/gpt-6-luna",
        temperature=0.7,
        stream_target="none",
    )
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    result = make_response(bot, messages, stream=False)

    assert result == "Mock response"
    _, kwargs = mock_completion.call_args
    assert kwargs["model"] == "responses/gpt-6-luna"
    assert kwargs["custom_llm_provider"] == "openai"
    assert "temperature" not in kwargs
    assert kwargs["stream"] is False


@patch("litellm.completion")
def test_simplebot_make_response_github_copilot_responses_only(
    mock_completion: MagicMock, copilot_model_cost: dict[str, Any]
) -> None:
    """Sync SimpleBot completions keep github_copilot/ Responses-only ids."""
    mock_completion.return_value = "Mock response"
    bot = SimpleBot(
        system_prompt="Test prompt",
        model_name="github_copilot/gpt-6-luna",
        temperature=0.7,
        stream_target="none",
    )
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]

    make_response(bot, messages, stream=False)

    _, kwargs = mock_completion.call_args
    assert kwargs["model"] == "github_copilot/gpt-6-luna"
    assert "temperature" not in kwargs


@patch("litellm.completion")
def test_structuredbot_passes_pydantic_response_format(
    mock_completion: MagicMock, copilot_model_cost: dict[str, Any]
) -> None:
    """Structured output still sends the Pydantic model as response_format."""
    mock_completion.return_value = "Mock response"
    bot = StructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="responses/gpt-6-luna",
        stream_target="none",
    )
    messages = [
        SystemMessage(content="Return JSON matching the schema."),
        HumanMessage(content="give me data"),
    ]

    make_response(bot, messages, stream=False)

    _, kwargs = mock_completion.call_args
    assert kwargs["response_format"] is ItemSchema
    assert kwargs["model"] == "responses/gpt-6-luna"
    assert "temperature" not in kwargs


@pytest.mark.asyncio
async def test_async_simplebot_responses_prefix(
    copilot_model_cost: dict[str, Any],
) -> None:
    """AsyncSimpleBot streams a mock response for a responses/ model."""
    bot = AsyncSimpleBot(
        system_prompt="Test",
        model_name="responses/gpt-6-luna",
        temperature=0.5,
        mock_response="hello world",
        stream_target="none",
    )
    chunks: list[str] = []
    async for delta in bot.stream_async("hi"):
        chunks.append(delta)
    assert "".join(chunks) == "hello world"


@pytest.mark.asyncio
async def test_async_simplebot_github_copilot_responses_only(
    copilot_model_cost: dict[str, Any],
) -> None:
    """AsyncSimpleBot works with github_copilot Responses-only models."""
    from litellm.types.utils import ModelResponse

    bot = AsyncSimpleBot(
        system_prompt="Test",
        model_name="github_copilot/gpt-6-luna",
        temperature=0.5,
        stream_target="none",
    )
    fake = ModelResponse(
        choices=[
            {
                "message": {"content": "copilot hello", "role": "assistant"},
                "finish_reason": "stop",
                "index": 0,
            }
        ]
    )
    with patch("litellm.acompletion", return_value=fake) as mock_acompletion:
        result = await bot("hi")

    assert result.content == "copilot hello"
    _, kwargs = mock_acompletion.call_args
    assert kwargs["model"] == "github_copilot/gpt-6-luna"
    assert "temperature" not in kwargs


@pytest.mark.asyncio
async def test_async_structuredbot_responses_prefix(
    copilot_model_cost: dict[str, Any],
) -> None:
    """AsyncStructuredBot streams one attempt for a responses/ model."""
    bot = AsyncStructuredBot(
        system_prompt="Return JSON matching the schema.",
        pydantic_model=ItemSchema,
        model_name="responses/gpt-6-luna",
        mock_response='{"value": "ok"}',
        stream_target="none",
    )
    chunks: list[str] = []
    async for delta in bot.stream_async("give me data"):
        chunks.append(delta)
    assert "".join(chunks) == '{"value": "ok"}'


@pytest.mark.asyncio
async def test_make_async_response_omits_temperature(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Async completions omit temperature for Responses-only models."""
    bot = AsyncSimpleBot(
        system_prompt="Test prompt",
        model_name="responses/gpt-6-luna",
        temperature=0.3,
        stream_target="none",
    )
    messages = [
        SystemMessage(content="Test prompt"),
        HumanMessage(content="Test message"),
    ]
    with patch("litellm.acompletion", return_value="async-mock") as mock_acompletion:
        result = await make_async_response(bot, messages, stream=False)

    assert result == "async-mock"
    _, kwargs = mock_acompletion.call_args
    assert kwargs["model"] == "responses/gpt-6-luna"
    assert "temperature" not in kwargs


# @spec CORE-RESP-030
def test_github_copilot_capability_lookup_does_not_call_openai_params(
    copilot_model_cost: dict[str, Any],
) -> None:
    """Copilot lookups must not call get_supported_openai_params (OAuth side effect)."""
    from llamabot.bot.model_capabilities import (
        model_supports_structured_output,
        model_supports_temperature,
    )

    with patch("litellm.get_supported_openai_params") as mock_params:
        mock_params.side_effect = AssertionError(
            "get_supported_openai_params must not run for github_copilot models"
        )
        assert model_supports_temperature("github_copilot/gpt-6-luna") is False
        assert model_supports_structured_output("github_copilot/gpt-6-luna") is True
        mock_params.assert_not_called()
