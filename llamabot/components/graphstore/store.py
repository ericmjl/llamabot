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


STUB_LABEL = "Entity"


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity of two vectors.

    :param left: First vector.
    :param right: Second vector.
    :return: Similarity in ``[-1, 1]``, or ``0.0`` when a vector has zero norm.
    :raises ValueError: If the vectors have different lengths.
    """
    if len(left) != len(right):
        raise ValueError(f"Embedding dimensions differ: {len(left)} vs {len(right)}.")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    n_results: int,
    rank_constant: int = 60,
) -> list[str]:
    """Fuse ranked id lists with reciprocal rank fusion.

    :param rankings: Ranked id lists, best first, one per retriever.
    :param n_results: Maximum number of ids to return.
    :param rank_constant: RRF ``k``; typical value is 60.
    :return: Fused ids, best first.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (rank_constant + rank)
    ordered = sorted(scores, key=lambda item: (-scores[item], item))
    return ordered[:n_results]


def vector_rank_ids(
    records: list[tuple[str, list[float], str]],
    query_vector: list[float],
) -> list[str]:
    """Rank entity ids by cosine similarity to ``query_vector``.

    :param records: Tuples of ``(entity_id, embedding, search_text)``.
    :param query_vector: Embedding of the query.
    :return: Entity ids, nearest first.
    """
    scored = [
        (cosine_similarity(query_vector, embedding), entity_id)
        for entity_id, embedding, _search_text in records
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entity_id for _, entity_id in scored]


def full_text_rank_ids(
    records: list[tuple[str, list[float], str]],
    query: str,
) -> list[str]:
    """Rank entity ids by query-token overlap with search text.

    :param records: Tuples of ``(entity_id, embedding, search_text)``.
    :param query: Original query string.
    :return: Entity ids with at least one overlapping token, best first.
    """
    query_tokens = [token for token in query.lower().split() if token]
    scored: list[tuple[float, str]] = []
    for entity_id, _embedding, search_text in records:
        text_lower = search_text.lower()
        overlap = sum(1 for token in query_tokens if token in text_lower)
        if overlap:
            scored.append((overlap / max(len(query_tokens), 1), entity_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entity_id for _, entity_id in scored]


def rank_seed_ids(
    records: list[tuple[str, list[float], str]],
    query: str,
    query_vector: list[float],
    n_results: int,
) -> list[str]:
    """Rank entity ids by fusing vector similarity with full-text overlap.

    :param records: Tuples of ``(entity_id, embedding, search_text)``.
    :param query: Original query string.
    :param query_vector: Embedding of the query.
    :param n_results: Maximum number of ids to return.
    :return: Seed entity ids, best first.
    """
    return reciprocal_rank_fusion(
        [
            vector_rank_ids(records, query_vector),
            full_text_rank_ids(records, query),
        ],
        n_results=n_results,
    )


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


def resolve_endpoint(
    name: str, extracted: list[Entity], existing: list[Entity]
) -> tuple[Entity, bool]:
    """Resolve a relation endpoint without wiping stored properties.

    Extracted entities win when the same name is present in this graph, so a
    later fully-labeled node can replace an auto-created stub. When the name
    already exists in the store and is not in ``extracted``, reuse that node
    and do not write. Multiple labels for the same name prefer a non-stub
    entity; ties use a stable ``label:name`` order.

    :param name: Entity name from a relation.
    :param extracted: Entities in the same ``ExtractedGraph``.
    :param existing: Entities already stored under this name.
    :return: Endpoint entity and whether it should be written.
    """
    extracted_matches = [entity for entity in extracted if entity.name == name]
    if extracted_matches:
        return extracted_matches[0], True
    if not existing:
        return Entity(name=name, label=STUB_LABEL), True
    labeled = [entity for entity in existing if entity.label != STUB_LABEL]
    candidates = labeled if labeled else existing
    candidates = sorted(candidates, key=lambda entity: entity.node_id())
    return candidates[0], False


def append_extracted_graph(
    store: Any,
    graph: ExtractedGraph,
    upsert_entity: Callable[[Entity], None] | None = None,
) -> None:
    """Upsert an extracted graph onto a store that implements entity helpers.

    :param store: Graph store with ``upsert_entity``, ``upsert_relation``,
        ``entities_for_name``, and ``replace_stub_entity``.
    :param graph: Entities and relations to add.
    :param upsert_entity: Optional entity writer for this append.
    """
    if upsert_entity is None:
        upsert_entity = store.upsert_entity
    for entity in graph.entities:
        upsert_entity(entity)
        store.replace_stub_entity(entity)
    for relation in graph.relations:
        source, write_source = resolve_endpoint(
            relation.source, graph.entities, store.entities_for_name(relation.source)
        )
        target, write_target = resolve_endpoint(
            relation.target, graph.entities, store.entities_for_name(relation.target)
        )
        if write_source:
            upsert_entity(source)
        if write_target:
            upsert_entity(target)
        store.upsert_relation(source.node_id(), relation, target.node_id())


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
