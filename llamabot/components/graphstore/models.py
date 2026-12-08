"""Pydantic models for extracted and retrieved knowledge graphs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """A node in a knowledge graph.

    :param name: Canonical name of the entity.
    :param label: Type or class of the entity, for example Person or Organization.
    :param properties: Optional extra attributes.
    """

    name: str = Field(description="Canonical name of the entity")
    label: str = Field(
        description="Type or class of the entity, for example Person or Organization"
    )
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional extra attributes as a JSON object",
    )

    def node_id(self) -> str:
        """Return the stable store identity ``label:name``.

        :return: Identity string used as the primary key in graph stores.
        """
        return f"{self.label}:{self.name}"

    def search_text(self) -> str:
        """Return text used for embedding and full-text ranking.

        :return: Name, label, and property pairs joined by spaces.
        """
        parts = [self.name, self.label]
        for key, value in self.properties.items():
            parts.append(str(key))
            parts.append(str(value))
        return " ".join(parts)


class Relation(BaseModel):
    """A directed edge in a knowledge graph.

    :param source: Name of the source entity.
    :param relation: Relationship type.
    :param target: Name of the target entity.
    :param properties: Optional extra attributes.
    :param quote: Verbatim sentence(s) from the source text that support this
        relation. Must be copied exactly, not paraphrased; see
        :func:`verify_quotes`.
    """

    source: str = Field(description="Name of the source entity")
    relation: str = Field(description="Relationship type")
    target: str = Field(description="Name of the target entity")
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional extra attributes as a JSON object",
    )
    quote: str | None = Field(
        default=None,
        description=(
            "Verbatim supporting sentence(s) copied exactly from the source "
            "text; do not paraphrase. Omit if the text does not state it."
        ),
    )

    def store_properties(self) -> dict[str, Any]:
        """Return properties including the quote, for persistence.

        :return: ``properties`` with ``quote`` added when present.
        """
        props = dict(self.properties)
        if self.quote:
            props.setdefault("quote", self.quote)
        return props


class ExtractedGraph(BaseModel):
    """Entities and relations extracted from one document or passage.

    :param entities: Nodes to upsert.
    :param relations: Edges to upsert. Source and target are entity names.
    """

    entities: list[Entity] = Field(
        default_factory=list,
        description="Nodes in the extracted graph",
    )
    relations: list[Relation] = Field(
        default_factory=list,
        description="Directed edges; source and target are entity names",
    )


def format_subgraph(entities: list[Entity], relations: list[Relation]) -> str:
    """Serialize a subgraph as LLM-ready context text.

    :param entities: Nodes to include.
    :param relations: Edges to include.
    :return: Readable entities-and-relations block, or a short empty message.
    """
    entity_lines: list[str] = []
    for entity in entities:
        extra = ""
        if entity.properties:
            pairs = ", ".join(
                f"{key}={value}" for key, value in entity.properties.items()
            )
            extra = f" {pairs}"
        entity_lines.append(f"- {entity.name} ({entity.label}){extra}")

    relation_lines = [
        f"- {rel.source} -[{rel.relation}]-> {rel.target}" for rel in relations
    ]
    parts: list[str] = []
    if entity_lines:
        parts.append("Entities:\n" + "\n".join(entity_lines))
    if relation_lines:
        parts.append("Relations:\n" + "\n".join(relation_lines))
    if not parts:
        return "The graph has no matching entities."
    return "\n\n".join(parts)


class RetrievedSubgraph(BaseModel):
    """Neighborhood returned by ``retrieve``.

    :param entities: Nodes in the expanded neighborhood.
    :param relations: Edges among those nodes.
    """

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)

    @property
    def text(self) -> str:
        """Return LLM-ready context for this subgraph.

        :return: Serialized entities and relations.
        """
        return format_subgraph(self.entities, self.relations)

    def __str__(self) -> str:
        """Return the LLM-ready text form.

        :return: Same string as :attr:`text`.
        """
        return self.text
