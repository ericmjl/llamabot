"""Tests for SQLiteVecDocStore."""

from pathlib import Path

import pytest

pytest.importorskip(
    "sqlite_vec",
    reason="sqlite-vec is not installed; install with `pip install llamabot[sqlite-vec]`",
)

from llamabot.components import docstore as docstore_module
from llamabot.components.docstore import (
    SQLiteVecDocStore,
    fts5_match_query,
    reciprocal_rank_fusion,
)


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
def sqlite_store(tmp_path, monkeypatch):
    """Return a SQLiteVecDocStore that uses the fake embedder.

    :param tmp_path: Pytest temporary directory.
    :param monkeypatch: Pytest monkeypatch fixture.
    :return: Store instance.
    """
    patch_embedder(monkeypatch)
    try:
        store = SQLiteVecDocStore(table_name="test-sqlite-vec", storage_path=tmp_path)
    except ImportError as exc:
        pytest.skip(str(exc))
    yield store
    store.reset()
    store.close()


def test_fts5_match_query_quotes_and_punctuation() -> None:
    """Quotes and punctuation are stripped; remaining tokens are quoted for MATCH."""
    assert fts5_match_query('Find "Python" now!') == '"Find" OR "Python" OR "now"'
    assert fts5_match_query("Python, programming?") == '"Python" OR "programming"'
    assert fts5_match_query("alphaomega!") == '"alphaomega"'
    assert fts5_match_query('"" !!!') is None


def test_reciprocal_rank_fusion_prefers_consensus() -> None:
    """Documents that rank highly in both lists should win fusion."""
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert fused[0] in (1, 2)
    assert 4 in fused
    assert 3 in fused


def test_sqlite_vec_append(sqlite_store) -> None:
    """append stores a document that retrieve can find."""
    document = "Python is a programming language with clean syntax."
    sqlite_store.append(document)
    retrieved = sqlite_store.retrieve("Python programming", n_results=1)
    assert len(retrieved) == 1
    assert retrieved[0] == document


def test_sqlite_vec_extend(sqlite_store) -> None:
    """extend stores several documents and retrieve returns them."""
    documents = [
        "Python is a programming language with clean syntax.",
        "FastAPI is a modern web framework for building APIs.",
        "Canine companions enjoy outdoor walks.",
    ]
    sqlite_store.extend(documents)
    python_docs = sqlite_store.retrieve("Python programming", n_results=1)
    assert len(python_docs) == 1
    assert "Python" in python_docs[0]

    all_docs = sqlite_store.retrieve("Python FastAPI canine", n_results=3)
    assert len(all_docs) == 3
    assert set(all_docs) == set(documents)


def test_sqlite_vec_append_avoids_duplicates(sqlite_store) -> None:
    """append skips a document that is already in the store."""
    document = "This is a unique test document."
    sqlite_store.append(document)
    sqlite_store.append(document)
    assert sqlite_store.existing_records.count(document) == 1


def test_sqlite_vec_extend_avoids_duplicates(sqlite_store) -> None:
    """extend skips documents that are already in the store."""
    sqlite_store.append("Document one")
    sqlite_store.extend(["Document one", "Document two"])
    assert len(sqlite_store.existing_records) == 2


def test_sqlite_vec_extend_skips_repeats_within_batch(sqlite_store) -> None:
    """extend stores a document repeated inside one batch only once."""
    sqlite_store.extend(["Document one", "Document one", "Document two"])
    assert sqlite_store.existing_records == ["Document one", "Document two"]
    assert sqlite_store.retrieve("Document", n_results=3).count("Document one") == 1


def test_sqlite_vec_retrieve_empty(sqlite_store) -> None:
    """retrieve on an empty store returns an empty list."""
    assert sqlite_store.retrieve("anything", n_results=5) == []


def test_sqlite_vec_contains(sqlite_store) -> None:
    """Membership checks the stored document text."""
    document = "Test document for membership check"
    sqlite_store.append(document)
    assert document in sqlite_store
    assert "Non-existent document" not in sqlite_store


def test_sqlite_vec_reset(sqlite_store) -> None:
    """reset clears documents so later retrieve returns nothing."""
    sqlite_store.append("Some document")
    sqlite_store.append("Another document")
    sqlite_store.reset()
    assert sqlite_store.existing_records == []
    assert sqlite_store.retrieve("document", n_results=5) == []


def test_sqlite_vec_n_results_capped(sqlite_store) -> None:
    """retrieve does not return more documents than were stored."""
    sqlite_store.extend(["Doc A", "Doc B"])
    results = sqlite_store.retrieve("document", n_results=10)
    assert len(results) == 2


def test_sqlite_vec_persistence(tmp_path, monkeypatch) -> None:
    """Documents survive closing the store and opening it again."""
    patch_embedder(monkeypatch)
    storage = Path(tmp_path)
    store1 = SQLiteVecDocStore(table_name="test-persistence", storage_path=storage)
    store1.reset()
    store1.append("Persistent document one")
    store1.append("Persistent document two")
    store1.close()

    store2 = SQLiteVecDocStore(table_name="test-persistence", storage_path=storage)
    assert "Persistent document one" in store2
    assert "Persistent document two" in store2
    results = store2.retrieve("Persistent", n_results=2)
    assert len(results) == 2
    store2.close()


def test_sqlite_vec_retrieve_quotes_and_punctuation(sqlite_store) -> None:
    """FTS5 retrieve still finds a keyword when the query has quotes and punctuation."""
    keyword_doc = "The treaty code is alphaomega and the rest is about baking bread."
    sqlite_store.append(keyword_doc)
    quoted = sqlite_store.retrieve('Find "alphaomega" now!', n_results=3)
    assert any("alphaomega" in doc for doc in quoted)
    punctuated = sqlite_store.retrieve("alphaomega, please?", n_results=3)
    assert any("alphaomega" in doc for doc in punctuated)


def test_sqlite_vec_hybrid_keyword_and_semantic(sqlite_store) -> None:
    """retrieve returns both a BM25 keyword hit and a semantic paraphrase hit."""
    keyword_doc = "The treaty code is alphaomega and the rest is about baking bread."
    semantic_doc = "Canine companions enjoy outdoor walks in the park."
    distractor = "Python is a programming language with clean syntax."
    sqlite_store.extend([keyword_doc, semantic_doc, distractor])

    keyword_hits = sqlite_store.retrieve("alphaomega", n_results=3)
    assert any("alphaomega" in doc for doc in keyword_hits)

    semantic_hits = sqlite_store.retrieve("dog", n_results=3)
    assert any("Canine" in doc for doc in semantic_hits)


def test_sqlite_vec_import_error(tmp_path, monkeypatch) -> None:
    """A missing sqlite-vec install raises ImportError with an install hint."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        """Block sqlite_vec imports to simulate a missing package.

        :param name: Module name being imported.
        :param args: Positional import args.
        :param kwargs: Keyword import args.
        :return: The real module when the name is allowed.
        """
        if name == "sqlite_vec":
            raise ModuleNotFoundError("No module named 'sqlite_vec'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="sqlite-vec is required"):
        SQLiteVecDocStore(table_name="test-import", storage_path=tmp_path)


def test_sqlite_vec_stores_share_sentence_transformer(tmp_path, monkeypatch) -> None:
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
    store1 = SQLiteVecDocStore(table_name="share-one", storage_path=tmp_path / "one")
    store2 = SQLiteVecDocStore(table_name="share-two", storage_path=tmp_path / "two")
    assert store1.embedder is shared
    assert store2.embedder is shared
    store1.close()
    store2.close()
