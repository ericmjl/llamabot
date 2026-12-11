"""LadybugDB implementation of :class:`AbstractGraphStore`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import slugify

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
    dump_properties,
    load_properties,
    rank_seed_ids,
    reciprocal_rank_fusion,
)


class LadybugGraphStore(AbstractGraphStore):
    """On-disk graph store backed by embedded LadybugDB.

    Uses an open-type subgraph (``CREATE GRAPH name ANY``) plus a typed
    ``Entity`` node table and ``Relation`` rel table so extracted labels need
    no extra DDL while vector search still has a ``FLOAT[n]`` column.

    :param graph_name: Named subgraph inside the Ladybug database file.
    :param storage_path: Directory that holds ``graphs.lbdb``.
    :param embedding_model: Sentence-transformers model for the default embedder.
    :param embedder: Optional embedding function. Tests should pass a fake.
    :param embed_many: Optional batch embedder using the same model as ``embedder``.
    """

    def __init__(
        self,
        graph_name: str,
        storage_path: Path = Path.home() / ".llamabot" / "ladybug",
        embedding_model: str = "minishlab/potion-base-8M",
        embedder: Callable[[str], list[float]] | None = None,
        embed_many: Callable[[list[str]], list[list[float]]] | None = None,
    ):
        try:
            import ladybug as lb
        except ImportError as exc:
            raise ImportError(
                "LadybugDB is required for LadybugGraphStore. "
                "Please `pip install llamabot[graph]`."
            ) from exc

        self.lb = lb
        self.graph_name = slugify.slugify(graph_name, separator="_")
        if not self.graph_name:
            raise ValueError("graph_name must contain at least one letter or digit.")
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.database_path = self.storage_path / "graphs.lbdb"
        self.embedding_model = embedding_model
        self.embedder = (
            embedder if embedder is not None else default_embedder(embedding_model)
        )
        self.embed_many = embed_many
        self.embedding_dim = len(self.embedder("dimension-probe"))
        self.db = lb.Database(str(self.database_path))
        self.conn = lb.Connection(self.db)
        self.ensure_schema()

    def append(self, graph: ExtractedGraph) -> None:
        """Upsert one extracted graph.

        :param graph: Entities and relations to add.
        """
        self.use_graph()
        if self.embed_many is None or not graph.entities:
            append_extracted_graph(self, graph)
            return

        texts = list(dict.fromkeys(entity.search_text() for entity in graph.entities))
        vectors = self.embed_many(texts)
        if len(vectors) != len(texts):
            raise ValueError("Batch embedder must return one vector per text.")
        if any(len(vector) != self.embedding_dim for vector in vectors):
            raise ValueError(
                f"Batch embedder vectors must have dimension {self.embedding_dim}."
            )
        embeddings = dict(zip(texts, vectors, strict=True))

        def upsert_with_embedding(entity: Entity) -> None:
            self.upsert_entity(entity, embedding=embeddings.get(entity.search_text()))

        append_extracted_graph(self, graph, upsert_with_embedding)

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
        self.use_graph()
        query_vector = self.embedder(query)
        seed_ids = self.seed_ids(query, query_vector, n_results)
        neighbor_ids = self.expand_ids(seed_ids, hops)
        return self.subgraph_for_ids(neighbor_ids)

    def reset(self) -> None:
        """Drop the named graph and recreate an empty schema."""
        graphs = self.graph_names()
        if self.graph_name in graphs:
            self.execute(f"DROP GRAPH `{self.graph_name}`")
        self.ensure_schema()

    def query(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute parameterized Cypher on the named graph.

        :param cypher: Cypher statement.
        :param params: Optional query parameters.
        :return: Rows as dictionaries.
        """
        self.use_graph()
        return self.execute(cypher, params)

    def close(self) -> None:
        """Close the Ladybug connection and database."""
        self.conn.close()
        self.db.close()

    def execute(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run Cypher and return dictionary rows.

        :param cypher: Cypher statement.
        :param params: Optional query parameters.
        :return: Rows as dictionaries. Empty when the statement returns no rows.
        """
        result = self.conn.execute(cypher, params)
        if result is None:
            return []
        if isinstance(result, list):
            rows: list[dict[str, Any]] = []
            for part in result:
                rows.extend(part.rows_as_dict().get_all())
            return rows
        return result.rows_as_dict().get_all()

    def graph_names(self) -> set[str]:
        """Return subgraph names in the database file.

        :return: Graph names.
        """
        rows = self.execute("CALL SHOW_GRAPHS() RETURN *")
        return {row["name"] for row in rows}

    def use_graph(self) -> None:
        """Switch the connection to this store's subgraph."""
        self.execute(f"USE GRAPH `{self.graph_name}`")

    def load_extensions(self) -> None:
        """INSTALL/LOAD VECTOR and FTS on this connection before USE GRAPH.

        Ladybug 0.23.1 keeps native HNSW/FTS indexes on disk, but after reopen
        ``SHOW_INDEXES`` reports ``extension_loaded=False`` even when LOAD
        succeeds, and MERGE then fails. Extensions are still loaded so a
        same-session index can be queried when Ladybug marks it loaded.
        """
        for extension in ("VECTOR", "FTS"):
            try:
                self.execute(f"INSTALL {extension}")
                self.execute(f"LOAD {extension}")
            except Exception:
                continue

    def ensure_schema(self) -> None:
        """Create the ANY graph and Entity/Relation tables.

        Native Ladybug vector/FTS indexes are not created. On Ladybug 0.23.1
        those indexes survive close/reopen but cannot be used for inserts
        after LOAD, so retrieve ranks embeddings in Python instead.
        """
        self.load_extensions()
        if self.graph_name not in self.graph_names():
            self.execute(f"CREATE GRAPH `{self.graph_name}` ANY")
        self.use_graph()
        self.execute(
            f"""
            CREATE NODE TABLE IF NOT EXISTS Entity(
              id STRING PRIMARY KEY,
              name STRING,
              label STRING,
              properties STRING,
              text STRING,
              embedding FLOAT[{self.embedding_dim}]
            )
            """
        )
        self.execute(
            """
            CREATE REL TABLE IF NOT EXISTS Relation(
              FROM Entity TO Entity,
              relation STRING,
              properties STRING
            )
            """
        )
        self.ensure_embedding_dim()

    def stored_embedding_dim(self) -> int | None:
        """Return the Entity.embedding array width stored on disk.

        :return: Dimension, or ``None`` if the column is missing.
        """
        try:
            rows = self.execute("CALL TABLE_INFO('Entity') RETURN *")
        except Exception:
            return None
        for row in rows:
            if row.get("name") != "embedding":
                continue
            type_str = str(row.get("type") or "")
            if type_str.startswith("FLOAT[") and type_str.endswith("]"):
                inner = type_str[len("FLOAT[") : -1]
                try:
                    return int(inner)
                except ValueError:
                    return None
        return None

    def ensure_embedding_dim(self) -> None:
        """Raise if the on-disk embedding width does not match the embedder."""
        stored = self.stored_embedding_dim()
        if stored is None:
            return
        if stored != self.embedding_dim:
            raise ValueError(
                f"LadybugGraphStore embedding dimension is {stored}, "
                f"but the embedder returned {self.embedding_dim}. "
                "Reopen with the same embedder or call reset()."
            )

    def index_rows(self) -> list[dict[str, Any]]:
        """Return SHOW_INDEXES rows, or an empty list if unavailable.

        :return: Index catalog rows.
        """
        try:
            return self.execute("CALL SHOW_INDEXES() RETURN *")
        except Exception:
            return []

    def native_index_loaded(self, index_name: str) -> bool:
        """Return whether a named index is present and its extension is loaded.

        :param index_name: Index name, for example ``entity_vec``.
        :return: True when Ladybug reports the extension loaded for that index.
        """
        for row in self.index_rows():
            name = row.get("index_name") or row.get("index name")
            if name == index_name:
                return bool(row.get("extension_loaded"))
        return False

    def upsert_entity(
        self, entity: Entity, embedding: list[float] | None = None
    ) -> None:
        """Insert or replace one entity node.

        :param entity: Entity to store.
        :param embedding: Precomputed embedding, or ``None`` to embed the text.
        """
        text = entity.search_text()
        if embedding is None:
            embedding = self.embedder(text)
        self.execute(
            """
            MERGE (e:Entity {id: $id})
            SET e.name = $name,
                e.label = $label,
                e.properties = $properties,
                e.text = $text,
                e.embedding = $embedding
            """,
            {
                "id": entity.node_id(),
                "name": entity.name,
                "label": entity.label,
                "properties": dump_properties(entity.properties),
                "text": text,
                "embedding": embedding,
            },
        )

    def upsert_relation(
        self, source_id: str, relation: Relation, target_id: str
    ) -> None:
        """Insert or replace one directed relation.

        :param source_id: Source node id.
        :param relation: Relation payload.
        :param target_id: Target node id.
        """
        self.execute(
            """
            MATCH (a:Entity {id: $src}), (b:Entity {id: $tgt})
            MERGE (a)-[r:Relation {relation: $rel}]->(b)
            SET r.properties = $properties
            """,
            {
                "src": source_id,
                "tgt": target_id,
                "rel": relation.relation,
                "properties": dump_properties(relation.store_properties()),
            },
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
        rows = self.execute(
            """
            MATCH (e:Entity {name: $name})
            RETURN e.name AS name, e.label AS label, e.properties AS properties
            """,
            {"name": name},
        )
        return [
            Entity(
                name=row["name"],
                label=row["label"],
                properties=load_properties(row["properties"]),
            )
            for row in rows
        ]

    def replace_stub_entity(self, entity: Entity) -> None:
        """Move relations off an auto-created stub onto a labeled entity.

        :param entity: Fully labeled entity that should replace ``Entity:name``.
        """
        if entity.label == STUB_LABEL:
            return
        stub_id = f"{STUB_LABEL}:{entity.name}"
        keep_id = entity.node_id()
        if stub_id == keep_id:
            return
        existing = self.execute(
            "MATCH (e:Entity {id: $id}) RETURN e.id AS id",
            {"id": stub_id},
        )
        if not existing:
            return
        self.execute(
            """
            MATCH (stub:Entity {id: $stub_id})
            MATCH (keep:Entity {id: $keep_id})
            MATCH (stub)-[r:Relation]->(t)
            MERGE (keep)-[r2:Relation {relation: r.relation}]->(t)
            SET r2.properties = r.properties
            DELETE r
            """,
            {"stub_id": stub_id, "keep_id": keep_id},
        )
        self.execute(
            """
            MATCH (stub:Entity {id: $stub_id})
            MATCH (keep:Entity {id: $keep_id})
            MATCH (s)-[r:Relation]->(stub)
            MERGE (s)-[r2:Relation {relation: r.relation}]->(keep)
            SET r2.properties = r.properties
            DELETE r
            """,
            {"stub_id": stub_id, "keep_id": keep_id},
        )
        self.execute(
            "MATCH (stub:Entity {id: $stub_id}) DELETE stub",
            {"stub_id": stub_id},
        )

    def all_records(self) -> list[tuple[str, list[float], str]]:
        """Return all entity ids, embeddings, and search text.

        :return: Tuples of ``(id, embedding, text)``.
        """
        rows = self.execute(
            "MATCH (e:Entity) RETURN e.id AS id, e.embedding AS embedding, "
            "e.text AS text"
        )
        records = []
        for row in rows:
            embedding = row["embedding"] or []
            records.append((row["id"], list(embedding), row["text"] or ""))
        return records

    def seed_ids(
        self, query: str, query_vector: list[float], n_results: int
    ) -> list[str]:
        """Select seed entity ids using vector index, FTS, then Python ranking.

        :param query: Query string.
        :param query_vector: Query embedding.
        :param n_results: Maximum number of seeds.
        :return: Seed ids, best first.
        """
        vector_ids: list[str] = []
        fts_ids: list[str] = []
        if self.native_index_loaded("entity_vec"):
            try:
                rows = self.execute(
                    """
                    CALL QUERY_VECTOR_INDEX('Entity', 'entity_vec', $query_vector, $k)
                    RETURN node.id AS id, distance
                    ORDER BY distance
                    """,
                    {"query_vector": query_vector, "k": n_results},
                )
                vector_ids = [row["id"] for row in rows if row.get("id")]
            except Exception:
                vector_ids = []
        if self.native_index_loaded("entity_fts"):
            try:
                rows = self.execute(
                    """
                    CALL QUERY_FTS_INDEX('Entity', 'entity_fts', $query, TOP := $k)
                    RETURN node.id AS id, score
                    ORDER BY score DESC
                    """,
                    {"query": query, "k": n_results},
                )
                fts_ids = [row["id"] for row in rows if row.get("id")]
            except Exception:
                fts_ids = []
        if vector_ids or fts_ids:
            return reciprocal_rank_fusion([vector_ids, fts_ids], n_results=n_results)
        return rank_seed_ids(self.all_records(), query, query_vector, n_results)

    def expand_ids(self, seed_ids: list[str], hops: int) -> list[str]:
        """Expand seed ids by an undirected hop radius.

        :param seed_ids: Seed node ids.
        :param hops: Expansion radius.
        :return: Seed ids plus neighbor ids.
        """
        if not seed_ids:
            return []
        radius = max(int(hops), 0)
        rows = self.execute(
            f"""
            MATCH (s:Entity)
            WHERE s.id IN $ids
            MATCH (s)-[*0..{radius}]-(n:Entity)
            RETURN DISTINCT n.id AS id
            """,
            {"ids": seed_ids},
        )
        found = [row["id"] for row in rows if row.get("id")]
        extra = [entity_id for entity_id in found if entity_id not in seed_ids]
        present = [entity_id for entity_id in seed_ids if entity_id in set(found)]
        if not present:
            present = list(seed_ids)
        return present + extra

    def subgraph_for_ids(self, node_ids: list[str]) -> RetrievedSubgraph:
        """Build a retrieved subgraph from node ids.

        :param node_ids: Node ids to include.
        :return: Entities and relations among those nodes.
        """
        if not node_ids:
            return RetrievedSubgraph()
        entity_rows = self.execute(
            """
            MATCH (e:Entity)
            WHERE e.id IN $ids
            RETURN e.id AS id, e.name AS name, e.label AS label,
                   e.properties AS properties
            """,
            {"ids": node_ids},
        )
        by_id = {row["id"]: row for row in entity_rows}
        entities = [
            Entity(
                name=by_id[node_id]["name"],
                label=by_id[node_id]["label"],
                properties=load_properties(by_id[node_id]["properties"]),
            )
            for node_id in node_ids
            if node_id in by_id
        ]
        rel_rows = self.execute(
            """
            MATCH (a:Entity)-[r:Relation]->(b:Entity)
            WHERE a.id IN $ids AND b.id IN $ids
            RETURN a.name AS source, r.relation AS relation, b.name AS target,
                   r.properties AS properties
            """,
            {"ids": node_ids},
        )
        relations = [
            Relation(
                source=row["source"],
                relation=row["relation"],
                target=row["target"],
                properties=load_properties(row["properties"]),
            )
            for row in rel_rows
        ]
        return RetrievedSubgraph(entities=entities, relations=relations)
