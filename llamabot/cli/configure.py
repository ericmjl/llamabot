"""LlamaBot configuration."""

import typer

from .utils import configure_environment_variable


app = typer.Typer()


@app.command()
def default_model(model_name=None):
    """Configure the default model for llamabot.

    If no model name is provided,
    or if the model name is not one that LiteLLM knows about,
    then the user will be prompted for a model name.

    :param model_name: The name of the model to be used for default
    """
    try:
        from prompt_toolkit import prompt
        from prompt_toolkit.completion import WordCompleter
    except ImportError:
        raise ImportError(
            "prompt_toolkit is not installed. Please install it with `pip install llamabot[cli]`."
        )

    from dotenv import load_dotenv

    from llamabot.config import configured_litellm, llamabotrc_path

    load_dotenv(llamabotrc_path)

    litellm = configured_litellm()
    model_cost = getattr(litellm, "model_cost", None) or {}
    available_models = sorted(
        name for name, info in model_cost.items() if info.get("mode") == "chat"
    )

    if model_name in available_models:
        configure_environment_variable(
            env_var="DEFAULT_LANGUAGE_MODEL", env_value=model_name
        )
        return

    completer = WordCompleter(available_models)

    typer.echo("These are the chat models known to LiteLLM:")
    for model in available_models:
        typer.echo(model)

    while True:
        default_model = prompt(
            "Please type the name of the model you'd like to use: ",
            completer=completer,
            complete_while_typing=True,
            default=available_models[-1],
        )
        if default_model in available_models:
            configure_environment_variable(
                env_var="DEFAULT_LANGUAGE_MODEL", env_value=default_model
            )
            break
