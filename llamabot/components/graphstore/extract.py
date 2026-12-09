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
    "Do not invent facts that are not in the text.\n\n"
    "QUOTE RULE (most important): every relation must carry a `quote` that is "
    "the exact sentence or passage from the source text supporting it. Copy "
    "the text character for character. Prefer the speaker's own words over "
    "any summary. If the document has a summary or abstract, do NOT quote "
    "from it; quote the body. If you cannot find an exact supporting passage, "
    "omit the relation rather than paraphrasing."
)


def normalize_for_match(text: str) -> str:
    """Lowercase, collapse whitespace, and strip punctuation for fuzzy containment.

    :param text: Text to normalize.
    :return: Normalized text.
    """
    import re

    text = (
        text.lower()
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def verify_quotes(
    graph: ExtractedGraph, source_text: str
) -> tuple[ExtractedGraph, list[str]]:
    """Drop relations whose quote is not actually present in the source text.

    A paraphrase is not evidence. Returns a filtered copy of ``graph`` keeping
    only relations whose ``quote`` appears in ``source_text`` (after
    whitespace/punctuation normalization), plus a reason for each dropped
    relation. Relations without a quote are kept.

    :param graph: Extracted graph to verify.
    :param source_text: The text it was extracted from.
    :return: (verified graph, list of drop reasons).
    """
    normalized = normalize_for_match(source_text)
    kept, dropped = [], []
    for relation in graph.relations:
        if not relation.quote:
            kept.append(relation)
            continue
        if normalize_for_match(relation.quote) in normalized:
            kept.append(relation)
        else:
            dropped.append(
                f"{relation.source} -[{relation.relation}]-> {relation.target}: "
                f"quote not found in source (paraphrase?): {relation.quote[:80]!r}"
            )
    return ExtractedGraph(entities=graph.entities, relations=kept), dropped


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


def find_passage(quote: str, source_text: str, radius: int = 600) -> str | None:
    """Return the paragraph surrounding a verified quote in the source text.

    Given a relation's quote, locate it in the source and return the surrounding
    passage (up to ``radius`` characters on each side, snapped to sentence
    boundaries when possible). This lets a graph serve verbatim detail without
    a separate text search: the quote is the anchor, the passage is the context.

    Matching uses the same normalization as :func:`verify_quotes`, so any quote
    that passed verification will be found here.

    :param quote: The verbatim quote stored on a relation.
    :param source_text: The full source document.
    :param radius: Characters of context to include on each side of the match.
    :return: The passage, or None if the quote is not found.
    """

    def norm_with_map(text: str) -> tuple[str, list[int]]:
        """Normalize text while remembering where each output char came from."""
        out, index = [], []
        text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        for i, ch in enumerate(text):
            if ch.isalnum():
                out.append(ch.lower())
                index.append(i)
            elif ch.isspace() and (not out or out[-1] != " "):
                out.append(" ")
                index.append(i)
        s = "".join(out).strip()
        return s, index[len(index) - len(s) :] if len(index) > len(s) else index

    src_n, src_idx = norm_with_map(source_text)
    q_n, _ = norm_with_map(quote)
    if not q_n:
        return None
    pos = src_n.find(q_n)
    if pos < 0:
        return None
    start_char = src_idx[pos]
    end_char = src_idx[min(pos + len(q_n) - 1, len(src_idx) - 1)] + 1

    lo = max(0, start_char - radius)
    hi = min(len(source_text), end_char + radius)
    # A passage is never the whole document: cap total size at 2*radius + quote.
    if hi - lo > 2 * radius + len(quote):
        hi = min(hi, lo + 2 * radius + len(quote))

    def trim_to_boundary(text: str, cut: int, forward: bool) -> int:
        """Move ``cut`` forward/backward to just past a sentence or paragraph break."""
        if forward:
            for i in range(cut, min(len(text), cut + radius)):
                if text[i] in ".!?\n":
                    return i + 1
            return cut
        for i in range(cut, max(0, cut - radius), -1):
            if text[i] in ".!?\n":
                return i + 1
        return cut

    # Advance lo to just after the preceding sentence break, but never past the quote.
    if lo > 0:
        new_lo = trim_to_boundary(source_text, lo, forward=True)
        if new_lo <= start_char:
            lo = new_lo
    # Back hi up to just after the previous sentence end, but never before the quote.
    if hi < len(source_text):
        new_hi = trim_to_boundary(source_text, hi, forward=False)
        if new_hi >= end_char:
            hi = new_hi
    return source_text[lo:hi].strip()
