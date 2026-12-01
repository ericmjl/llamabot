"""Thin StructuredBot wrapper that extracts :class:`ExtractedGraph` from text."""

from __future__ import annotations

from typing import Any

from llamabot.components.graphstore.models import ExtractedGraph
from llamabot.config import default_language_model

EXTRACT_GRAPH_SYSTEM_PROMPT = (
    "You are an expert at extracting knowledge graphs from text.\n\n"
    "Return entities and directed relations that are explicitly supported "
    "by the text. Use short canonical names. Use a PascalCase label for each "
    "entity type (Person, Organization, Place, Concept, and similar). "
    "Relation types should be short verbs or verb phrases in a stable style "
    "(KNOWS, WORKS_AT, LOCATED_IN, PART_OF). "
    "Do not invent facts that are not in the text."
)


class KnowledgeGraphBot:
    """Extract an :class:`ExtractedGraph` from text using StructuredBot.

    :param model_name: LiteLLM model name. Defaults to the configured language model.
    :param system_prompt: Optional override for the extraction instructions.
    :param completion_kwargs: Extra keyword arguments forwarded to StructuredBot.
    """

    def __init__(
        self,
        model_name: str | None = None,
        system_prompt: str | None = None,
        **completion_kwargs: Any,
    ):
        from llamabot.bot.structuredbot import StructuredBot

        self.bot = StructuredBot(
            system_prompt=system_prompt or EXTRACT_GRAPH_SYSTEM_PROMPT,
            pydantic_model=ExtractedGraph,
            model_name=model_name or default_language_model(),
            stream_target=completion_kwargs.pop("stream_target", "none"),
            **completion_kwargs,
        )

    def __call__(self, text: str) -> ExtractedGraph:
        """Extract a graph from ``text``.

        :param text: Source document or passage.
        :return: Validated extracted graph.
        """
        result = self.bot(text)
        if isinstance(result, ExtractedGraph):
            return result
        return ExtractedGraph.model_validate(result)


def extract_graph(
    text: str,
    model_name: str | None = None,
    bot: KnowledgeGraphBot | Any | None = None,
    **completion_kwargs: Any,
) -> ExtractedGraph:
    """Extract an :class:`ExtractedGraph` from text.

    :param text: Source document or passage.
    :param model_name: LiteLLM model name used when ``bot`` is not provided.
    :param bot: Optional callable (including :class:`KnowledgeGraphBot`) so tests
        can inject a mock instead of calling an LLM.
    :param completion_kwargs: Extra keyword arguments for :class:`KnowledgeGraphBot`.
    :return: Validated extracted graph.
    """
    extractor = (
        bot
        if bot is not None
        else KnowledgeGraphBot(model_name=model_name, **completion_kwargs)
    )
    return extractor(text)
