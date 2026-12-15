"""Tests for DuckDBDocStore."""

from pathlib import Path

import pytest

pytest.importorskip(
    "duckdb",
    reason="duckdb is not installed; install with `pip install llamabot[duckdb]`",
)

from llamabot.components import docstore as docstore_module
from llamabot.components.docstore import DuckDBDocStore


class FakeEmbedder:
    """Tiny embedder that maps a few word groups onto fixed dimensions.

    Keyword-only tokens such as ``alphaomega`` are ignored when embedding so
    BM25 can retrieve them while vector search does not. Semantic groups share
    a dimension so paraphrases match without sharing keywords.

    :param name: Model name requested by the store; unused.
    """

    dim = 8
    semantic_groups = {
        0: {"dog", "canine", "puppy", "hound"},
        1: {"python", "programming", "syntax", "language"},
    }
    keyword_skip = {"alphaomega"}

    def __init__(self, name: str = "fake") -> None:
        self.name = name

    def get_sentence_embedding_dimension(self) -> int:
        """Return the fake embedding width.

        :return: Embedding dimension.
        """
        return self.dim

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        """Embed texts with a handful of hand-coded semantic groups.

        :param texts: String or list of strings to embed.
        :param convert_to_numpy: Unused; present to match sentence-transformers.
        :param show_progress_bar: Unused; present to match sentence-transformers.
        :return: Nested list of float vectors.
        """
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            words = {token.strip(".,!?").lower() for token in text.split()}
            words -= self.keyword_skip
            for dim, group in self.semantic_groups.items():
                if words & group:
                    vec[dim] = 1.0
            if not any(vec):
                for word in sorted(words):
                    vec[2 + (sum(ord(ch) for ch in word) % 6)] += 1.0
            norm = sum(v * v for v in vec) ** 0.5
            if norm:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def patch_embedder(monkeypatch) -> None:
    """Replace the shared sentence-transformer loader with FakeEmbedder.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(
        docstore_module,
        "shared_sentence_transformer",
        lambda name: FakeEmbedder(name),
    )


@pytest.fixture
def duckdb_store(tmp_path, monkeypatch):
    """Return a DuckDBDocStore that uses the fake embedder.

    :param tmp_path: Pytest temporary directory.
    :param monkeypatch: Pytest monkeypatch fixture.
    :return: Store instance.
    """
    patch_embedder(monkeypatch)
    try:
        store = DuckDBDocStore(table_name="test-duckdb", storage_path=tmp_path)
    except ImportError as exc:
        pytest.skip(str(exc))
    yield store
    store.reset()
    store.close()


def test_duckdb_append(duckdb_store) -> None:
    """append stores a document that retrieve can find."""
    document = "Python is a programming language with clean syntax."
    duckdb_store.append(document)
    retrieved = duckdb_store.retrieve("Python programming", n_results=1)
    assert len(retrieved) == 1
    assert retrieved[0] == document


def test_duckdb_extend(duckdb_store) -> None:
    """extend stores several documents and retrieve returns them."""
    documents = [
        "Python is a programming language with clean syntax.",
        "FastAPI is a modern web framework for building APIs.",
        "Canine companions enjoy outdoor walks.",
    ]
    duckdb_store.extend(documents)
    python_docs = duckdb_store.retrieve("Python programming", n_results=1)
    assert len(python_docs) == 1
    assert "Python" in python_docs[0]

    all_docs = duckdb_store.retrieve("Python FastAPI canine", n_results=3)
    assert len(all_docs) == 3
    assert set(all_docs) == set(documents)


def test_duckdb_append_avoids_duplicates(duckdb_store) -> None:
    """append skips a document that is already in the store."""
    document = "This is a unique test document."
    duckdb_store.append(document)
    duckdb_store.append(document)
    assert duckdb_store.existing_records.count(document) == 1


def test_duckdb_extend_avoids_duplicates(duckdb_store) -> None:
    """extend skips documents that are already in the store."""
    duckdb_store.append("Document one")
    duckdb_store.extend(["Document one", "Document two"])
    assert len(duckdb_store.existing_records) == 2


def test_duckdb_extend_skips_repeats_within_batch(duckdb_store) -> None:
    """extend stores a document repeated inside one batch only once."""
    duckdb_store.extend(["Document one", "Document one", "Document two"])
    assert duckdb_store.existing_records == ["Document one", "Document two"]
    assert duckdb_store.retrieve("Document", n_results=3).count("Document one") == 1


def test_duckdb_retrieve_empty(duckdb_store) -> None:
    """retrieve on an empty store returns an empty list."""
    assert duckdb_store.retrieve("anything", n_results=5) == []


def test_duckdb_contains(duckdb_store) -> None:
    """Membership checks the stored document text."""
    document = "Test document for membership check"
    duckdb_store.append(document)
    assert document in duckdb_store
    assert "Non-existent document" not in duckdb_store


def test_duckdb_reset(duckdb_store) -> None:
    """reset clears documents so later retrieve returns nothing."""
    duckdb_store.append("Some document")
    duckdb_store.append("Another document")
    duckdb_store.reset()
    assert duckdb_store.existing_records == []
    assert duckdb_store.retrieve("document", n_results=5) == []


def test_duckdb_n_results_capped(duckdb_store) -> None:
    """retrieve does not return more documents than were stored."""
    duckdb_store.extend(["Doc A", "Doc B"])
    results = duckdb_store.retrieve("document", n_results=10)
    assert len(results) == 2


def test_duckdb_persistence(tmp_path, monkeypatch) -> None:
    """Documents survive closing the store and opening it again."""
    patch_embedder(monkeypatch)
    storage = Path(tmp_path)
    store1 = DuckDBDocStore(table_name="test-persistence", storage_path=storage)
    store1.reset()
    store1.append("Persistent document one")
    store1.append("Persistent document two")
    store1.close()

    store2 = DuckDBDocStore(table_name="test-persistence", storage_path=storage)
    assert "Persistent document one" in store2
    assert "Persistent document two" in store2
    results = store2.retrieve("Persistent", n_results=2)
    assert len(results) == 2
    store2.close()


def test_duckdb_retrieve_quotes_and_punctuation(duckdb_store) -> None:
    """DuckDB FTS retrieve still finds a keyword when the query has quotes and punctuation."""
    keyword_doc = "The treaty code is alphaomega and the rest is about baking bread."
    duckdb_store.append(keyword_doc)
    quoted = duckdb_store.retrieve('Find "alphaomega" now!', n_results=3)
    assert any("alphaomega" in doc for doc in quoted)
    punctuated = duckdb_store.retrieve("alphaomega, please?", n_results=3)
    assert any("alphaomega" in doc for doc in punctuated)
    keyword_ids = duckdb_store.keyword_ranked_ids('Find "alphaomega" now!', n_results=3)
    assert keyword_ids


def test_duckdb_hybrid_keyword_and_semantic(duckdb_store) -> None:
    """retrieve returns both a BM25 keyword hit and a semantic paraphrase hit."""
    keyword_doc = "The treaty code is alphaomega and the rest is about baking bread."
    semantic_doc = "Canine companions enjoy outdoor walks in the park."
    distractor = "Python is a programming language with clean syntax."
    duckdb_store.extend([keyword_doc, semantic_doc, distractor])

    keyword_hits = duckdb_store.retrieve("alphaomega", n_results=3)
    assert any("alphaomega" in doc for doc in keyword_hits)

    semantic_hits = duckdb_store.retrieve("dog", n_results=3)
    assert any("Canine" in doc for doc in semantic_hits)


def test_duckdb_static_fts_keyword_after_reopen(tmp_path, monkeypatch) -> None:
    """Static FTS indexes a keyword-only doc appended after reopen.

    DuckDB 2.x can keep FTS incremental via triggers. The incremental-create
    path is disabled so this test always exercises the static fallback:
    rebuild after writes, persist, reopen, append, retrieve.
    """
    patch_embedder(monkeypatch)
    monkeypatch.setattr(
        DuckDBDocStore, "create_incremental_fts_index", lambda self: False
    )
    storage = Path(tmp_path)
    store1 = DuckDBDocStore(table_name="test-static-fts", storage_path=storage)
    store1.reset()
    store1.append("Some document about baking bread.")
    assert store1.fts_incremental is False
    store1.close()

    store2 = DuckDBDocStore(table_name="test-static-fts", storage_path=storage)
    assert store2.fts_incremental is False
    keyword_doc = "The treaty code is alphaomega and the rest is about baking bread."
    store2.append(keyword_doc)
    keyword_ids = store2.keyword_ranked_ids("alphaomega", n_results=5)
    assert keyword_ids
    hits = store2.retrieve("alphaomega", n_results=5)
    assert any("alphaomega" in doc for doc in hits)
    store2.close()


def test_duckdb_context_manager_closes(tmp_path, monkeypatch) -> None:
    """Leaving a with-block checkpoints and closes the DuckDB connection."""
    patch_embedder(monkeypatch)
    with DuckDBDocStore(table_name="test-with", storage_path=tmp_path) as store:
        store.append("Document inside the with block.")
        assert store.connection is not None
    assert store.connection is None


def test_duckdb_import_error(tmp_path, monkeypatch) -> None:
    """A missing duckdb install raises ImportError with an install hint."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        """Block duckdb imports to simulate a missing package.

        :param name: Module name being imported.
        :param args: Positional import args.
        :param kwargs: Keyword import args.
        :return: The real module when the name is allowed.
        """
        if name == "duckdb":
            raise ModuleNotFoundError("No module named 'duckdb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="duckdb is required"):
        DuckDBDocStore(table_name="test-import", storage_path=tmp_path)


def test_duckdb_stores_share_sentence_transformer(tmp_path, monkeypatch) -> None:
    """Two stores reuse the shared transformer instead of loading it twice."""
    shared = FakeEmbedder("fake-model")

    def loader(model_name: str) -> FakeEmbedder:
        """Return one shared fake embedder.

        :param model_name: Model name requested by the store.
        :return: The shared fake embedder.
        """
        assert model_name == "minishlab/potion-base-8M"
        return shared

    monkeypatch.setattr(docstore_module, "shared_sentence_transformer", loader)
    try:
        store1 = DuckDBDocStore(table_name="share-one", storage_path=tmp_path / "one")
        store2 = DuckDBDocStore(table_name="share-two", storage_path=tmp_path / "two")
    except ImportError as exc:
        pytest.skip(str(exc))
    assert store1.embedder is shared
    assert store2.embedder is shared
    store1.close()
    store2.close()
