"""Tests for llamabot.cli.configure."""

from types import SimpleNamespace

import prompt_toolkit
import pytest


@pytest.fixture
def fake_catalog(monkeypatch):
    """Patch LiteLLM's catalog with a small static one.

    :param monkeypatch: Pytest monkeypatch fixture.
    :return: The fake model_cost dictionary the command will see.
    """
    catalog = {
        "gpt-4o": {"mode": "chat"},
        "gpt-5.2": {"mode": "chat"},
        "anthropic/claude-sonnet-4-5": {"mode": "chat"},
        "text-embedding-3-small": {"mode": "embedding"},
        "whisper-1": {"mode": "audio_transcription"},
    }
    monkeypatch.setattr(
        "llamabot.config.configured_litellm",
        lambda: SimpleNamespace(model_cost=catalog),
    )
    return catalog


def capture_config_writes(monkeypatch) -> list:
    """Capture calls to configure_environment_variable.

    :param monkeypatch: Pytest monkeypatch fixture.
    :return: List of (env_var, env_value) tuples written by the command.
    """
    writes = []
    monkeypatch.setattr(
        "llamabot.cli.configure.configure_environment_variable",
        lambda env_var, env_value: writes.append((env_var, env_value)),
    )
    return writes


def test_known_model_writes_default_language_model(fake_catalog, monkeypatch):
    """A model present in the catalog is written without prompting."""
    writes = capture_config_writes(monkeypatch)
    prompt_calls = []

    def fake_prompt(*args, **kwargs):
        """Record any prompt call; the command must not prompt for known models."""
        prompt_calls.append(args)
        return "gpt-4o"

    monkeypatch.setattr(prompt_toolkit, "prompt", fake_prompt)

    from llamabot.cli.configure import default_model

    default_model("gpt-4o")

    assert writes == [("DEFAULT_LANGUAGE_MODEL", "gpt-4o")]
    assert prompt_calls == []


def test_unknown_model_prompts_then_writes(fake_catalog, monkeypatch, capsys):
    """An unknown model name triggers the interactive prompt and writes the pick."""
    writes = capture_config_writes(monkeypatch)
    monkeypatch.setattr(
        prompt_toolkit, "prompt", lambda *args, **kwargs: "anthropic/claude-sonnet-4-5"
    )

    from llamabot.cli.configure import default_model

    default_model("definitely-not-a-model")

    out = capsys.readouterr().out
    assert "These are the chat models known to LiteLLM:" in out
    # Only chat-capable models are listed; embeddings and audio are excluded.
    assert "text-embedding-3-small" not in out
    assert "whisper-1" not in out
    assert writes == [("DEFAULT_LANGUAGE_MODEL", "anthropic/claude-sonnet-4-5")]
