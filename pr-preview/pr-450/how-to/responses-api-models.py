# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = [
#     "llamabot",
#     "marimo>=0.17.0",
#     "pydantic",
# ]
#
# [tool.uv.sources]
# llamabot = { path = "../..", editable = true }
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Use Responses-only models with LlamaBot

    Some providers expose models that only accept the OpenAI **Responses** API
    (`/v1/responses`), not `/v1/chat/completions`. GitHub Copilot examples include
    `github_copilot/gpt-6-luna` and the `mai-code-*` family. LlamaBot still calls
    LiteLLM's `completion` / `acompletion` so streaming and message parsing stay
    the same; LiteLLM routes those calls to Responses under the hood.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Model strings

    Pass either of these as `model_name`:

    - `responses/<id>` — LiteLLM's chat-to-Responses bridge. LlamaBot sets
      `custom_llm_provider="openai"` when you do not set a provider yourself, which
      is what the pinned LiteLLM 1.82.x series needs for this prefix.
    - `github_copilot/<id>` — LiteLLM's Copilot provider. Capability checks and
      temperature handling use Copilot catalog metadata; native Copilot Responses
      routing depends on the LiteLLM version.

    Configure provider credentials with environment variables such as
    `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, or
    `GITHUB_COPILOT_API_KEY`. Do not paste API keys into Python source.

    ```python
    import llamabot as lmb

    bot = lmb.SimpleBot(
        "Summarize the input.",
        model_name="responses/gpt-6-luna",
        stream_target="none",
    )
    ```
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Structured output

    `StructuredBot` / `AsyncStructuredBot` treat `responses/<id>` as the underlying
    model for schema support. Copilot Responses-only rows that set
    `supports_response_schema` (for example `github_copilot/gpt-6-luna`) are
    accepted. Models that truly lack schema support still raise `ValueError`.

    ```python
    from pydantic import BaseModel
    import llamabot as lmb

    class Item(BaseModel):
        value: str

    bot = lmb.StructuredBot(
        "Return JSON matching the schema.",
        pydantic_model=Item,
        model_name="responses/gpt-6-luna",
        stream_target="none",
    )
    ```

    The Pydantic model is still passed as LiteLLM `response_format`. LiteLLM maps
    that onto the Responses API JSON-schema field.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Temperature

    LlamaBot omits `temperature` for Responses-only models (catalog `mode` is
    `responses` with no `/v1/chat/completions` endpoint). Chat models such as
    `github_copilot/gpt-4o` and `gpt-5.2` keep the configured temperature.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## `api="responses"`

    To force the Responses bridge without rewriting the model string yourself:

    ```python
    import os
    import llamabot as lmb

    bot = lmb.AsyncSimpleBot(
        "Summarize the input.",
        model_name="github_copilot/gpt-6-luna",
        api="responses",
        custom_llm_provider="openai",
        api_key=os.environ["GITHUB_COPILOT_API_KEY"],
        base_url="https://api.githubcopilot.com",
        extra_headers={"Editor-Version": "canvas-chat/1.0"},
        stream_target="none",
    )
    ```

    `api="responses"` is consumed by LlamaBot (it becomes `responses/<id>`) and is
    not forwarded to LiteLLM. This is the public extension point for apps such as
    canvas-chat: keep Copilot `base_url` / headers in `completion_kwargs`, and drop
    monkeypatches of `completion_kwargs_for_messages` and
    `supports_response_schema`.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Helpers

    `responses_model_name` rewrites Copilot and bare ids into LiteLLM's
    `responses/<id>` form. Capability helpers answer structured-output and
    temperature questions without calling LiteLLM helpers that can start Copilot
    OAuth.
    """
    )


@app.cell
def _():
    from llamabot.bot.model_capabilities import responses_model_name

    rewritten = responses_model_name("github_copilot/gpt-6-luna")
    rewritten


if __name__ == "__main__":
    app.run()
