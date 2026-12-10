"""Tests for knowledge-graph stores and extraction helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from llamabot.components.graphstore import (
    AbstractGraphStore,
    Entity,
    ExtractedGraph,
    KnowledgeGraphBot,
    LadybugGraphStore,
    NetworkXGraphStore,
    Relation,
    RetrievedSubgraph,
    extract_graph,
    format_subgraph,
)
from llamabot.components.graphstore.ladybug import (
    stale_native_index_rows,
)
from llamabot.components.graphstore.store import (
    cosine_similarity,
    reciprocal_rank_fusion,
    resolve_endpoint,
)


def split_hybrid_embedder(text: str) -> list[float]:
    """Return embeddings that diverge from token overlap.

    ``vector-magnet`` / ``semantic`` map to ``[1, 0]``; everything else maps
    to ``[0, 1]``. Used to test hybrid fusion of vector and full-text ranks.

    :param text: Input text.
    :return: Two-dimensional embedding.
    """
    lowered = text.lower()
    if "vector-magnet" in lowered or "semantic" in lowered:
        return [1.0, 0.0]
    return [0.0, 1.0]


def token_embedder(text: str, dim: int = 32) -> list[float]:
    """Return a deterministic bag-of-tokens embedding for tests.

    :param text: Input text.
    :param dim: Embedding width.
    :return: L2-normalized vector.
    """
    vector = [0.0] * dim
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "little") % dim
        vector[index] += 1.0
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def person_graph() -> ExtractedGraph:
    """Return a small fixture graph for hop-expansion tests.

    :return: Alice knows Bob, Bob knows Carol, Alice works at Acme.
    """
    return ExtractedGraph(
        entities=[
            Entity(name="Alice", label="Person", properties={"role": "researcher"}),
            Entity(name="Bob", label="Person"),
            Entity(name="Carol", label="Person"),
            Entity(name="Acme", label="Organization"),
        ],
        relations=[
            Relation(source="Alice", relation="KNOWS", target="Bob"),
            Relation(source="Bob", relation="KNOWS", target="Carol"),
            Relation(source="Alice", relation="WORKS_AT", target="Acme"),
        ],
    )


@pytest.fixture
def networkx_store() -> NetworkXGraphStore:
    """Return an empty in-memory graph store.

    :return: NetworkX graph store with the test embedder.
    """
    return NetworkXGraphStore(embedder=token_embedder)


@pytest.fixture
def ladybug_store(tmp_path: Path) -> LadybugGraphStore:
    """Return an empty Ladybug graph store, skipping if Ladybug is missing.

    :param tmp_path: Pytest temporary directory.
    :return: Ladybug graph store with the test embedder.
    """
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="test_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    yield store
    store.close()


@pytest.fixture(params=["networkx", "ladybug"])
def graph_store(request, tmp_path: Path):
    """Yield each concrete store implementation.

    :param request: Pytest request for the parameter.
    :param tmp_path: Pytest temporary directory.
    :return: A graph store using the test embedder.
    """
    if request.param == "networkx":
        yield NetworkXGraphStore(embedder=token_embedder)
        return
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="param_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    yield store
    store.close()


def test_entity_node_id_and_search_text():
    """Entities expose a stable id and searchable text."""
    entity = Entity(name="Alice", label="Person", properties={"role": "lead"})
    assert entity.node_id() == "Person:Alice"
    assert "Alice" in entity.search_text()
    assert "Person" in entity.search_text()
    assert "lead" in entity.search_text()


def test_format_subgraph_is_llm_ready():
    """Retrieved subgraph text lists entities and relations."""
    entities = [
        Entity(name="Alice", label="Person", properties={"role": "lead"}),
        Entity(name="Bob", label="Person"),
    ]
    relations = [Relation(source="Alice", relation="KNOWS", target="Bob")]
    text = format_subgraph(entities, relations)
    assert "Alice (Person) role=lead" in text
    assert "Alice -[KNOWS]-> Bob" in text
    empty = RetrievedSubgraph()
    assert "no matching entities" in empty.text


def test_abstract_graph_store_methods_raise():
    """The abstract store does not implement persistence methods."""
    store = AbstractGraphStore()
    graph = ExtractedGraph()
    with pytest.raises(NotImplementedError):
        store.append(graph)
    with pytest.raises(NotImplementedError):
        store.extend([graph])
    with pytest.raises(NotImplementedError):
        store.retrieve("query")
    with pytest.raises(NotImplementedError):
        store.reset()
    with pytest.raises(NotImplementedError):
        store.query("RETURN 1")


# @spec GRAPH-STORE-002, GRAPH-STORE-004
def test_append_and_retrieve_seed(graph_store):
    """Appending a graph makes Alice retrievable as the top seed."""
    graph_store.append(person_graph())
    result = graph_store.retrieve("Alice", n_results=1, hops=0)
    names = [entity.name for entity in result.entities]
    assert names[0] == "Alice"
    assert "Alice" in result.text


# @spec GRAPH-STORE-003
def test_extend_appends_each_graph(graph_store):
    """extend upserts every ExtractedGraph in the list."""
    first = ExtractedGraph(
        entities=[Entity(name="Alice", label="Person")],
        relations=[],
    )
    second = ExtractedGraph(
        entities=[Entity(name="Dana", label="Person")],
        relations=[],
    )
    graph_store.extend([first, second])
    alice = graph_store.retrieve("Alice", n_results=1, hops=0)
    dana = graph_store.retrieve("Dana", n_results=1, hops=0)
    assert alice.entities[0].name == "Alice"
    assert dana.entities[0].name == "Dana"


# @spec GRAPH-STORE-004
def test_retrieve_expands_one_hop(graph_store):
    """One hop from Alice includes Bob and Acme but not Carol."""
    graph_store.append(person_graph())
    result = graph_store.retrieve("Alice", n_results=1, hops=1)
    names = {entity.name for entity in result.entities}
    assert {"Alice", "Bob", "Acme"} <= names
    assert "Carol" not in names
    rel_types = {rel.relation for rel in result.relations}
    assert "KNOWS" in rel_types
    assert "WORKS_AT" in rel_types


# @spec GRAPH-STORE-004
def test_retrieve_expands_two_hops(graph_store):
    """Two hops from Alice include Carol."""
    graph_store.append(person_graph())
    result = graph_store.retrieve("Alice", n_results=1, hops=2)
    names = {entity.name for entity in result.entities}
    assert "Carol" in names


# @spec GRAPH-STORE-005
def test_reset_clears_the_graph(graph_store):
    """reset removes entities so retrieve returns an empty subgraph."""
    graph_store.append(person_graph())
    graph_store.reset()
    result = graph_store.retrieve("Alice", n_results=5, hops=2)
    assert result.entities == []
    assert result.relations == []


def test_append_is_idempotent_for_same_entity(graph_store):
    """Appending the same entity twice keeps a single node."""
    graph = ExtractedGraph(
        entities=[Entity(name="Alice", label="Person", properties={"role": "lead"})],
        relations=[],
    )
    graph_store.append(graph)
    graph_store.append(
        ExtractedGraph(
            entities=[
                Entity(name="Alice", label="Person", properties={"role": "director"})
            ],
            relations=[],
        )
    )
    result = graph_store.retrieve("Alice", n_results=5, hops=0)
    alices = [entity for entity in result.entities if entity.name == "Alice"]
    assert len(alices) == 1
    assert alices[0].properties.get("role") == "director"


def test_relation_creates_stub_for_missing_endpoint(graph_store):
    """A relation to an unnamed entity inserts a stub node."""
    graph_store.append(
        ExtractedGraph(
            entities=[Entity(name="Alice", label="Person")],
            relations=[Relation(source="Alice", relation="KNOWS", target="Eve")],
        )
    )
    result = graph_store.retrieve("Eve", n_results=1, hops=1)
    names = {entity.name for entity in result.entities}
    assert "Eve" in names
    assert "Alice" in names


def test_networkx_query_is_not_implemented(networkx_store):
    """NetworkX has no Cypher escape hatch."""
    with pytest.raises(NotImplementedError, match="Cypher"):
        networkx_store.query("MATCH (n) RETURN n")


def test_ladybug_query_cypher(ladybug_store):
    """Ladybug query runs parameterized Cypher on the named graph."""
    ladybug_store.append(person_graph())
    rows = ladybug_store.query(
        "MATCH (e:Entity {name: $name}) RETURN e.name AS name, e.label AS label",
        {"name": "Alice"},
    )
    assert rows[0]["name"] == "Alice"
    assert rows[0]["label"] == "Person"


def test_ladybug_persists_across_reopen(tmp_path: Path):
    """Closing and reopening the same path keeps appended entities."""
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="persist_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    store.append(person_graph())
    store.close()

    reopened = LadybugGraphStore(
        graph_name="persist_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    result = reopened.retrieve("Alice", n_results=1, hops=1)
    names = {entity.name for entity in result.entities}
    assert "Alice" in names
    assert "Bob" in names
    reopened.close()


def test_ladybug_append_after_reopen(tmp_path: Path):
    """A new entity appended after close/reopen is retrievable by keyword and vector."""
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="reopen_write_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    store.append(person_graph())
    store.close()

    reopened = LadybugGraphStore(
        graph_name="reopen_write_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    reopened.append(
        ExtractedGraph(
            entities=[
                Entity(
                    name="Dana",
                    label="Person",
                    properties={"role": "editor"},
                )
            ],
            relations=[],
        )
    )
    by_keyword = reopened.retrieve("Dana", n_results=1, hops=0)
    assert by_keyword.entities[0].name == "Dana"
    by_vector = reopened.retrieve("editor", n_results=3, hops=0)
    names = {entity.name for entity in by_vector.entities}
    assert "Dana" in names
    reopened.close()


def test_stale_native_index_rows_filters_by_extension_loaded():
    """Only unloadable HNSW/FTS indexes are stale; loaded or unknown rows stay."""
    rows = [
        {
            "table_name": "Entity",
            "index_name": "entity_vec",
            "index_type": "HNSW",
            "extension_loaded": False,
        },
        {
            "table_name": "Entity",
            "index_name": "entity_fts",
            "index_type": "FTS",
            "extension_loaded": False,
        },
        {
            "table_name": "Entity",
            "index_name": "live_vec",
            "index_type": "HNSW",
            "extension_loaded": True,
        },
        {
            "table_name": "Entity",
            "index_name": "mystery",
            "index_type": "BTREE",
            "extension_loaded": False,
        },
    ]
    stale = stale_native_index_rows(rows)
    assert {row["index_name"] for row in stale} == {"entity_vec", "entity_fts"}
    assert stale_native_index_rows([]) == []


def test_ladybug_reopen_with_stale_native_indexes(tmp_path: Path):
    """Reopening a store with legacy native indexes heals or explains clearly.

    Older versions of LadybugGraphStore created HNSW/FTS indexes. Ladybug
    persists them but cannot restore them after reopen, and any insert
    into the indexed table then fails at bind time. On Ladybug 0.23.1 the
    drop also fails (the drop procedures read index config that was never
    restored), so the constructor raises a clear error pointing at
    reset(). Where Ladybug can drop the index, the constructor must heal
    the store and keep writes working.
    """
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="stale_idx_kg",
        storage_path=tmp_path,
        embedder=token_embedder,
    )
    store.append(person_graph())
    store.load_extensions()
    store.use_graph()
    store.execute(
        "CALL CREATE_VECTOR_INDEX('Entity', 'entity_vec', 'embedding', "
        "metric := 'cosine')"
    )
    store.execute(
        "CALL CREATE_FTS_INDEX('Entity', 'entity_fts', ['text', 'name', 'label'])"
    )
    loaded = {
        row["index_name"] for row in store.index_rows() if row.get("extension_loaded")
    }
    assert {"entity_vec", "entity_fts"} <= loaded
    store.close()

    try:
        reopened = LadybugGraphStore(
            graph_name="stale_idx_kg",
            storage_path=tmp_path,
            embedder=token_embedder,
        )
    except RuntimeError as exc:
        # Ladybug 0.23.1 cannot drop a stale index that lives inside a
        # named graph. The store must surface that at open with recovery
        # steps instead of failing cryptically on the first append.
        assert "stale" in str(exc)
        assert "reset()" in str(exc)
        return

    assert stale_native_index_rows(reopened.index_rows()) == []
    reopened.append(
        ExtractedGraph(
            entities=[
                Entity(name="Dana", label="Person", properties={"role": "editor"})
            ],
            relations=[],
        )
    )
    by_keyword = reopened.retrieve("Dana", n_results=1, hops=0)
    assert by_keyword.entities[0].name == "Dana"
    by_vector = reopened.retrieve("editor", n_results=3, hops=0)
    assert "Dana" in {entity.name for entity in by_vector.entities}
    reopened.close()


def test_ladybug_reopen_rejects_embedding_dimension_mismatch(tmp_path: Path):
    """Reopening with a different embedding width raises a clear error."""
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )

    def embed32(text: str) -> list[float]:
        return token_embedder(text, dim=32)

    def embed8(text: str) -> list[float]:
        return token_embedder(text, dim=8)

    store = LadybugGraphStore(
        graph_name="dim_kg",
        storage_path=tmp_path,
        embedder=embed32,
    )
    store.append(person_graph())
    store.close()
    with pytest.raises(ValueError, match="embedding dimension is 32"):
        LadybugGraphStore(
            graph_name="dim_kg",
            storage_path=tmp_path,
            embedder=embed8,
        )


def test_ladybug_missing_install_message(mocker):
    """Constructing LadybugGraphStore without ladybug explains the extra."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ladybug" or name.startswith("ladybug."):
            raise ImportError("No module named ladybug")
        return real_import(name, *args, **kwargs)

    mocker.patch("builtins.__import__", side_effect=fake_import)
    with pytest.raises(ImportError, match="pip install llamabot\\[graph\\]"):
        LadybugGraphStore(graph_name="missing", embedder=token_embedder)


def test_graphstore_module_import_does_not_import_ladybug():
    """Importing the package must not import ladybug until store construction."""
    import subprocess
    import sys

    script = (
        "import sys; "
        "import llamabot.components.graphstore as graphstore; "
        "mods = [n for n in sys.modules "
        "if n == 'ladybug' or n.startswith('ladybug.')]; "
        "assert graphstore.LadybugGraphStore is not None; "
        "print(len(mods))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "0", result.stderr


def test_extract_graph_uses_injected_bot():
    """extract_graph returns the injected bot's ExtractedGraph."""
    expected = ExtractedGraph(
        entities=[Entity(name="Ada", label="Person")],
        relations=[],
    )

    def fake_bot(text: str) -> ExtractedGraph:
        assert "Ada" in text
        return expected

    result = extract_graph("Ada invented programming notes.", bot=fake_bot)
    assert result == expected


def test_extract_graph_constructs_knowledge_graph_bot(mocker):
    """extract_graph builds KnowledgeGraphBot when no bot is injected."""
    expected = ExtractedGraph(
        entities=[Entity(name="Ada", label="Person")],
        relations=[],
    )
    fake_bot = mocker.MagicMock(return_value=expected)
    mocker.patch(
        "llamabot.components.graphstore.extract.KnowledgeGraphBot",
        return_value=fake_bot,
    )
    result = extract_graph("Ada Lovelace", model_name="gpt-4o-mini")
    assert result == expected
    fake_bot.assert_called_once_with("Ada Lovelace")


def test_knowledge_graph_bot_uses_structuredbot(mocker):
    """KnowledgeGraphBot constructs StructuredBot with ExtractedGraph."""
    expected = ExtractedGraph(
        entities=[Entity(name="Ada", label="Person")],
        relations=[],
    )
    structured = mocker.MagicMock()
    structured.return_value = expected
    mock_cls = mocker.patch(
        "llamabot.bot.structuredbot.StructuredBot",
        return_value=structured,
    )
    bot = KnowledgeGraphBot(model_name="ollama_chat/gemma2:2b")
    result = bot("Ada Lovelace wrote notes.")
    assert result == expected
    kwargs = mock_cls.call_args.kwargs
    assert kwargs["pydantic_model"] is ExtractedGraph
    assert kwargs["model_name"] == "ollama_chat/gemma2:2b"
    assert kwargs["stream_target"] == "none"


def test_relation_endpoint_does_not_wipe_existing_properties(graph_store):
    """Appending only Alice-KNOWS-Eve keeps Alice's stored properties."""
    graph_store.append(
        ExtractedGraph(
            entities=[
                Entity(
                    name="Alice",
                    label="Person",
                    properties={"role": "researcher"},
                )
            ],
            relations=[],
        )
    )
    graph_store.append(
        ExtractedGraph(
            entities=[],
            relations=[Relation(source="Alice", relation="KNOWS", target="Eve")],
        )
    )
    result = graph_store.retrieve("Alice", n_results=1, hops=1)
    alices = [entity for entity in result.entities if entity.name == "Alice"]
    assert len(alices) == 1
    assert alices[0].label == "Person"
    assert alices[0].properties.get("role") == "researcher"
    names = {entity.name for entity in result.entities}
    assert "Eve" in names


def test_labeled_entity_replaces_auto_stub(graph_store):
    """A later fully-labeled Eve replaces the auto-created Entity stub."""
    graph_store.append(
        ExtractedGraph(
            entities=[Entity(name="Alice", label="Person")],
            relations=[Relation(source="Alice", relation="KNOWS", target="Eve")],
        )
    )
    graph_store.append(
        ExtractedGraph(
            entities=[
                Entity(
                    name="Eve",
                    label="Person",
                    properties={"role": "editor"},
                )
            ],
            relations=[],
        )
    )
    result = graph_store.retrieve("Eve", n_results=5, hops=1)
    eves = [entity for entity in result.entities if entity.name == "Eve"]
    assert len(eves) == 1
    assert eves[0].label == "Person"
    assert eves[0].properties.get("role") == "editor"
    assert any(
        rel.source == "Alice" and rel.target == "Eve" for rel in result.relations
    )


def test_shared_name_relation_does_not_wipe_either_label(graph_store):
    """A nameless Alice endpoint does not overwrite Person or Organization Alice."""
    graph_store.append(
        ExtractedGraph(
            entities=[
                Entity(
                    name="Alice",
                    label="Person",
                    properties={"role": "researcher"},
                ),
                Entity(
                    name="Alice",
                    label="Organization",
                    properties={"kind": "lab"},
                ),
            ],
            relations=[],
        )
    )
    graph_store.append(
        ExtractedGraph(
            entities=[],
            relations=[Relation(source="Alice", relation="KNOWS", target="Eve")],
        )
    )
    person = graph_store.retrieve("researcher", n_results=5, hops=0)
    persons = [
        entity
        for entity in person.entities
        if entity.name == "Alice" and entity.label == "Person"
    ]
    assert persons[0].properties.get("role") == "researcher"
    org = graph_store.retrieve("lab", n_results=5, hops=0)
    orgs = [
        entity
        for entity in org.entities
        if entity.name == "Alice" and entity.label == "Organization"
    ]
    assert orgs[0].properties.get("kind") == "lab"


def test_endpoint_uses_extracted_label_when_name_is_shared(graph_store):
    """A relation to Alice matches the extracted Person, not Organization."""
    graph_store.append(
        ExtractedGraph(
            entities=[
                Entity(
                    name="Alice",
                    label="Person",
                    properties={"role": "researcher"},
                ),
                Entity(
                    name="Alice",
                    label="Organization",
                    properties={"kind": "lab"},
                ),
            ],
            relations=[],
        )
    )
    graph_store.append(
        ExtractedGraph(
            entities=[Entity(name="Alice", label="Person")],
            relations=[Relation(source="Alice", relation="KNOWS", target="Bob")],
        )
    )
    neighborhood = graph_store.retrieve("Bob", n_results=1, hops=1)
    names = {entity.name for entity in neighborhood.entities}
    assert "Alice" in names
    org = graph_store.retrieve("lab", n_results=5, hops=0)
    orgs = [
        entity
        for entity in org.entities
        if entity.name == "Alice" and entity.label == "Organization"
    ]
    assert orgs
    assert orgs[0].properties.get("kind") == "lab"


def test_resolve_endpoint_reuses_existing_without_write():
    """Existing endpoints are returned as-is and must not be rewritten."""
    alice = Entity(name="Alice", label="Person", properties={"role": "researcher"})
    entity, should_write = resolve_endpoint("Alice", extracted=[], existing=[alice])
    assert should_write is False
    assert entity.properties.get("role") == "researcher"
    stub, write_stub = resolve_endpoint("Eve", extracted=[], existing=[])
    assert write_stub is True
    assert stub.label == "Entity"


def test_reciprocal_rank_fusion_keeps_full_text_hits():
    """RRF keeps an FTS-only hit instead of truncating behind vector ranks."""
    vector_ids = ["VecNode", "Other"]
    fts_ids = ["KeywordHit"]
    fused = reciprocal_rank_fusion([vector_ids, fts_ids], n_results=2)
    assert "VecNode" in fused
    assert "KeywordHit" in fused


def hybrid_graph() -> ExtractedGraph:
    """Return one vector-only node and one keyword-only node.

    :return: Extracted graph for hybrid retrieval tests.
    """
    return ExtractedGraph(
        entities=[
            Entity(
                name="VecNode",
                label="Thing",
                properties={"note": "vector-magnet"},
            ),
            Entity(name="KeywordHit", label="Thing"),
        ],
        relations=[],
    )


def test_retrieve_fuses_vector_and_full_text_networkx():
    """NetworkX retrieve returns both a vector seed and a keyword-only seed."""
    store = NetworkXGraphStore(embedder=split_hybrid_embedder)
    store.append(hybrid_graph())
    result = store.retrieve("semantic KeywordHit", n_results=2, hops=0)
    names = {entity.name for entity in result.entities}
    assert names == {"VecNode", "KeywordHit"}


def test_retrieve_fuses_vector_and_full_text_ladybug(tmp_path: Path):
    """Ladybug retrieve returns both a vector seed and a keyword-only seed."""
    pytest.importorskip(
        "ladybug",
        reason="ladybug is not installed; install with `pip install llamabot[graph]`",
    )
    store = LadybugGraphStore(
        graph_name="hybrid_kg",
        storage_path=tmp_path,
        embedder=split_hybrid_embedder,
    )
    try:
        store.append(hybrid_graph())
        result = store.retrieve("semantic KeywordHit", n_results=2, hops=0)
        names = {entity.name for entity in result.entities}
        assert names == {"VecNode", "KeywordHit"}
    finally:
        store.close()


def test_cosine_similarity_rejects_dimension_mismatch():
    """Cosine similarity raises when vector widths differ."""
    with pytest.raises(ValueError, match="Embedding dimensions differ"):
        cosine_similarity([1.0, 0.0], [1.0])


# ---------------------------------------------------------------- quote fidelity


def test_relation_quote_rides_into_store_properties():
    """A relation's quote is persisted alongside its properties."""
    from llamabot.components.graphstore.models import Entity, ExtractedGraph, Relation
    from llamabot.components.graphstore.networkx_store import NetworkXGraphStore

    class Dummy:
        def __call__(self, text: str, **_ignored) -> list[float]:
            return [0.0, 1.0]

    store = NetworkXGraphStore(embedder=Dummy())
    graph = ExtractedGraph(
        entities=[
            Entity(name="Alice", label="Person"),
            Entity(name="Acme", label="Org"),
        ],
        relations=[
            Relation(
                source="Alice",
                relation="WORKS_AT",
                target="Acme",
                quote="Alice said she works at Acme.",
            )
        ],
    )
    store.append(graph)
    props = store.graph.get_edge_data("Person:Alice", "Org:Acme")
    assert any(
        d["properties"].get("quote") == "Alice said she works at Acme."
        for d in props.values()
    )


def test_verify_quotes_drops_paraphrase_keeps_verbatim():
    """Paraphrased quotes are dropped with a reason; exact quotes survive."""
    from llamabot.components.graphstore.extract import verify_quotes
    from llamabot.components.graphstore.models import Entity, ExtractedGraph, Relation

    source = (
        "Bill Gargano said the largest pharma spent 3.8 billion dollars on its LLM."
    )
    graph = ExtractedGraph(
        entities=[Entity(name="Bill Gargano", label="Person")],
        relations=[
            Relation(
                source="Bill Gargano",
                relation="CITES_STAT",
                target="3.8B spend",
                quote="the largest pharma spent 3.8 billion dollars on its LLM",
            ),
            Relation(
                source="Bill Gargano",
                relation="CITES_STAT",
                target="60% layoffs",
                quote="the pharma laid off sixty percent of validators",
            ),  # paraphrase
            Relation(
                source="Bill Gargano", relation="SPOKE_AT", target="Conference"
            ),  # no quote: kept
        ],
    )
    verified, dropped = verify_quotes(graph, source)
    assert len(verified.relations) == 2
    assert len(dropped) == 1 and "paraphrase" in dropped[0]


def test_verify_quotes_tolerates_curly_quotes_and_whitespace():
    """Normalization lets a quote match despite typographic apostrophes and line breaks."""
    from llamabot.components.graphstore.extract import verify_quotes
    from llamabot.components.graphstore.models import Entity, ExtractedGraph, Relation

    source = "It’s the FDA’s top focus,\n  and auditors look for trends."
    graph = ExtractedGraph(
        entities=[Entity(name="FDA", label="Org")],
        relations=[
            Relation(
                source="FDA",
                relation="FOCUSES_ON",
                target="trends",
                quote="It's the FDA's top focus, and auditors look for trends.",
            )
        ],
    )
    verified, dropped = verify_quotes(graph, source)
    assert len(verified.relations) == 1 and dropped == []


def test_relation_without_quote_still_works():
    """Backward compatibility: relations without quotes construct and persist."""
    from llamabot.components.graphstore.models import Relation

    r = Relation(source="A", relation="KNOWS", target="B")
    assert r.quote is None
    assert r.store_properties() == {}


def test_find_passage_returns_surrounding_context():
    """Given a verified quote, return the surrounding sentence-bounded passage."""
    from llamabot.components.graphstore.extract import find_passage

    filler = ("Logistics and housekeeping continue at length. ") * 40  # ~2,300 chars
    closing = (" Questions were deferred to the panel. ") * 40
    source = (
        filler
        + "Bill Gargano took the stage. The largest pharma spent 3.8 billion dollars on its LLM. "
        + "He said they report about sixty percent confidence. Then he moved on to drift. "
        + closing
    )
    quote = "The largest pharma spent 3.8 billion dollars on its LLM."
    passage = find_passage(quote, source, radius=150)
    assert passage is not None
    assert quote in passage
    assert "sixty percent confidence" in passage  # context after the quote
    assert "Bill Gargano took the stage" in passage  # context before the quote
    assert passage.count("Logistics") < 5  # bounded: not the whole document
    assert passage.count("deferred to the panel") < 5
    assert len(passage) < 150 * 2 + len(quote) + 200  # roughly the requested window


def test_find_passage_returns_none_when_quote_absent():
    from llamabot.components.graphstore.extract import find_passage

    assert find_passage("not in the text", "some other text") is None
