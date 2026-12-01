"""Abstract graph store interface and ranking helpers."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from llamabot.components.graphstore.models import (
    Entity,
    ExtractedGraph,
    RetrievedSubgraph,
)


class AbstractGraphStore:
    """Abstract knowledge-graph store for LlamaBot."""

    def append(self, graph: ExtractedGraph) -> None:
        """Upsert one extracted graph into the store.

        :param graph: Entities and relations to add.
        :raises NotImplementedError: If the store is not implemented.
        """
        raise NotImplementedError()

    def extend(self, graphs: list[ExtractedGraph]) -> None:
        """Upsert several extracted graphs into the store.

        :param graphs: Extracted graphs to add, in order.
        :raises NotImplementedError: If the store is not implemented.
        """
        raise NotImplementedError()

    def retrieve(
        self, query: str, n_results: int = 10, hops: int = 2
    ) -> RetrievedSubgraph:
        """Retrieve a neighborhood around entities matching ``query``.

        :param query: Natural-language or keyword query.
        :param n_results: Maximum number of seed entities.
        :param hops: Undirected expansion radius from each seed.
        :return: Subgraph of seeds plus neighbors.
        :raises NotImplementedError: If the store is not implemented.
        """
        raise NotImplementedError()

    def reset(self) -> None:
        """Remove all entities and relations from the store.

        :raises NotImplementedError: If the store is not implemented.
        """
        raise NotImplementedError()

    def query(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run a backend-specific Cypher query.

        :param cypher: Cypher statement.
        :param params: Optional query parameters.
        :return: Rows as dictionaries.
        :raises NotImplementedError: If the store is not implemented.
        """
        raise NotImplementedError()


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity of two vectors.

    :param left: First vector.
    :param right: Second vector.
    :return: Similarity in ``[-1, 1]``, or ``0.0`` when a vector has zero norm.
    """
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def rank_seed_ids(
    records: list[tuple[str, list[float], str]],
    query: str,
    query_vector: list[float],
    n_results: int,
) -> list[str]:
    """Rank entity ids by vector similarity combined with token overlap.

    :param records: Tuples of ``(entity_id, embedding, search_text)``.
    :param query: Original query string.
    :param query_vector: Embedding of the query.
    :param n_results: Maximum number of ids to return.
    :return: Seed entity ids, best first.
    """
    query_tokens = [token for token in query.lower().split() if token]
    scored: list[tuple[float, str]] = []
    for entity_id, embedding, search_text in records:
        vector_score = cosine_similarity(query_vector, embedding)
        text_lower = search_text.lower()
        overlap = sum(1 for token in query_tokens if token in text_lower)
        full_text_score = overlap / max(len(query_tokens), 1)
        scored.append((vector_score + 0.15 * full_text_score, entity_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entity_id for _, entity_id in scored[:n_results]]


def dump_properties(properties: dict[str, Any]) -> str:
    """Serialize entity or relation properties as JSON.

    :param properties: Property mapping.
    :return: JSON object string.
    """
    return json.dumps(properties, default=str, sort_keys=True)


def load_properties(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Deserialize properties stored as JSON.

    :param raw: JSON string, mapping, or null.
    :return: Property mapping.
    """
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    loaded = json.loads(raw)
    if isinstance(loaded, dict):
        return loaded
    return {}


def resolve_entity(
    name: str, extracted: list[Entity], existing_ids_for_name: list[str]
) -> Entity:
    """Resolve a relation endpoint name to an entity, creating a stub if needed.

    :param name: Entity name from a relation.
    :param extracted: Entities in the same ``ExtractedGraph``.
    :param existing_ids_for_name: Store ids already known for this name.
    :return: Entity to upsert as the endpoint.
    """
    matches = [entity for entity in extracted if entity.name == name]
    if matches:
        return matches[0]
    if existing_ids_for_name:
        stored_id = existing_ids_for_name[0]
        label, _, stored_name = stored_id.partition(":")
        if stored_name:
            return Entity(name=stored_name, label=label or "Entity")
        return Entity(name=name, label="Entity")
    return Entity(name=name, label="Entity")


def default_embedder(
    embedding_model: str,
) -> Callable[[str], list[float]]:
    """Build an embedder from the shared sentence-transformers cache.

    :param embedding_model: Sentence-transformers model name.
    :return: Function mapping text to a float vector.
    :raises ImportError: If sentence-transformers is not installed.
    """
    from llamabot.components.docstore import shared_sentence_transformer

    transformer = shared_sentence_transformer(embedding_model)

    def embed(text: str) -> list[float]:
        """Embed one string.

        :param text: Input text.
        :return: Embedding vector.
        """
        vector = transformer.encode(text)
        return vector.tolist()

    return embed
