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
