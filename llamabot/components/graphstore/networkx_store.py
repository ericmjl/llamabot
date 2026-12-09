"""In-memory NetworkX implementation of :class:`AbstractGraphStore`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from llamabot.components.graphstore.models import (
    Entity,
    ExtractedGraph,
    Relation,
    RetrievedSubgraph,
)
from llamabot.components.graphstore.store import (
    STUB_LABEL,
    AbstractGraphStore,
    append_extracted_graph,
    default_embedder,
    rank_seed_ids,
)


class NetworkXGraphStore(AbstractGraphStore):
    """In-memory graph store backed by networkx.

    :param embedder: Optional embedding function. When omitted, uses
        sentence-transformers ``embedding_model``.
    :param embedding_model: Sentence-transformers model name for the default
        embedder.
    """

    def __init__(
        self,
        embedder: Callable[[str], list[float]] | None = None,
        embedding_model: str = "minishlab/potion-base-8M",
    ):
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError(
                "networkx is required for NetworkXGraphStore. "
                "Please `pip install llamabot[graph]` to use the in-memory graph store."
            ) from exc

        self.nx = nx
        self.graph = nx.MultiDiGraph()
        self.embedding_model = embedding_model
        self.embedder = (
            embedder if embedder is not None else default_embedder(embedding_model)
        )

    def append(self, graph: ExtractedGraph) -> None:
        """Upsert one extracted graph.

        :param graph: Entities and relations to add.
        """
        append_extracted_graph(self, graph)

    def extend(self, graphs: list[ExtractedGraph]) -> None:
        """Upsert several extracted graphs.

        :param graphs: Extracted graphs to add, in order.
        """
        for graph in graphs:
            self.append(graph)

    def retrieve(
        self, query: str, n_results: int = 10, hops: int = 2
    ) -> RetrievedSubgraph:
        """Retrieve a neighborhood around entities matching ``query``.

        :param query: Natural-language or keyword query.
        :param n_results: Maximum number of seed entities.
        :param hops: Undirected expansion radius from each seed.
        :return: Subgraph of seeds plus neighbors.
        """
        records = []
        for node_id, data in self.graph.nodes(data=True):
            records.append(
                (node_id, list(data.get("embedding") or []), data.get("text", ""))
            )
        query_vector = self.embedder(query)
        seed_ids = rank_seed_ids(records, query, query_vector, n_results)
        neighbor_ids = self.expand_ids(seed_ids, hops)
        return self.subgraph_for_ids(neighbor_ids)

    def reset(self) -> None:
        """Remove all entities and relations."""
        self.graph.clear()

    def query(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """NetworkX has no Cypher engine.

        :param cypher: Unused Cypher statement.
        :param params: Unused query parameters.
        :raises NotImplementedError: Always; use :class:`LadybugGraphStore` for Cypher.
        """
        raise NotImplementedError(
            "NetworkXGraphStore has no Cypher engine. "
            "Use LadybugGraphStore.query for Cypher, or inspect the in-memory graph."
        )

    def upsert_entity(self, entity: Entity) -> None:
        """Insert or replace one entity node.

        :param entity: Entity to store.
        """
        embedding = self.embedder(entity.search_text())
        self.graph.add_node(
            entity.node_id(),
            name=entity.name,
            label=entity.label,
            properties=dict(entity.properties),
            text=entity.search_text(),
            embedding=embedding,
        )

    def upsert_relation(
        self, source_id: str, relation: Relation, target_id: str
    ) -> None:
        """Insert or replace one directed relation.

        :param source_id: Source node id.
        :param relation: Relation payload.
        :param target_id: Target node id.
        """
        edge_data = self.graph.get_edge_data(source_id, target_id)
        if edge_data:
            for data in edge_data.values():
                if data.get("relation") == relation.relation:
                    data["properties"] = relation.store_properties()
                    return
        self.graph.add_edge(
            source_id,
            target_id,
            relation=relation.relation,
            properties=relation.store_properties(),
        )

    def ids_for_name(self, name: str) -> list[str]:
        """Return stored node ids whose entity name matches.

        :param name: Entity name.
        :return: Matching node ids.
        """
        return [entity.node_id() for entity in self.entities_for_name(name)]

    def entities_for_name(self, name: str) -> list[Entity]:
        """Return stored entities whose name matches.

        :param name: Entity name.
        :return: Matching entities, including properties.
        """
        entities = []
        for _node_id, data in self.graph.nodes(data=True):
            if data.get("name") != name:
                continue
            entities.append(
                Entity(
                    name=data["name"],
                    label=data["label"],
                    properties=dict(data.get("properties") or {}),
                )
            )
        return entities

    def replace_stub_entity(self, entity: Entity) -> None:
        """Move relations off an auto-created stub onto a labeled entity.

        :param entity: Fully labeled entity that should replace ``Entity:name``.
        """
        if entity.label == STUB_LABEL:
            return
        stub_id = f"{STUB_LABEL}:{entity.name}"
        keep_id = entity.node_id()
        if stub_id == keep_id or stub_id not in self.graph:
            return
        for _src, target, data in list(self.graph.out_edges(stub_id, data=True)):
            self.graph.add_edge(
                keep_id,
                target,
                relation=data.get("relation"),
                properties=dict(data.get("properties") or {}),
            )
        for source, _tgt, data in list(self.graph.in_edges(stub_id, data=True)):
            self.graph.add_edge(
                source,
                keep_id,
                relation=data.get("relation"),
                properties=dict(data.get("properties") or {}),
            )
        self.graph.remove_node(stub_id)

    def expand_ids(self, seed_ids: list[str], hops: int) -> list[str]:
        """Expand seed ids by an undirected hop radius.

        :param seed_ids: Seed node ids.
        :param hops: Expansion radius.
        :return: Seed ids plus neighbor ids, preserving seed order then others.
        """
        present = [seed for seed in seed_ids if seed in self.graph]
        if not present:
            return []
        undirected = self.graph.to_undirected()
        found: set[str] = set()
        for seed in present:
            ego = self.nx.ego_graph(undirected, seed, radius=hops)
            found.update(ego.nodes())
        extra = [node_id for node_id in found if node_id not in present]
        return present + extra

    def subgraph_for_ids(self, node_ids: list[str]) -> RetrievedSubgraph:
        """Build a retrieved subgraph from node ids.

        :param node_ids: Node ids to include.
        :return: Entities and relations among those nodes.
        """
        id_set = set(node_ids)
        entities = []
        for node_id in node_ids:
            data = self.graph.nodes[node_id]
            entities.append(
                Entity(
                    name=data["name"],
                    label=data["label"],
                    properties=dict(data.get("properties") or {}),
                )
            )
        relations = []
        for source, target, data in self.graph.edges(data=True):
            if source not in id_set or target not in id_set:
                continue
            relations.append(
                Relation(
                    source=self.graph.nodes[source]["name"],
                    relation=data["relation"],
                    target=self.graph.nodes[target]["name"],
                    properties=dict(data.get("properties") or {}),
                )
            )
        return RetrievedSubgraph(entities=entities, relations=relations)
