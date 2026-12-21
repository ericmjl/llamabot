"""Tests for the document store."""

import tempfile
from pathlib import Path

import pyarrow as pa
import pytest
from lancedb.rerankers.base import Reranker

from llamabot.components.docstore import (
    LanceDBDocStore,
)


class IdentityReranker(Reranker):
    """Pass-through LanceDB reranker that does not load ColBERT weights.

    Independently solved pixi test environments can pull a transformers
    version whose ``PreTrainedModel`` expects ``all_tied_weights_keys``,
    which ``ColBERTModel`` does not define. Unit tests also must not
    download embedding models.

    :param column: Document column name, matching ColbertReranker.
    """

    def __init__(self, column: str = "document", **kwargs):
        super().__init__(return_score="relevance")
        self.column = column

    def attach_relevance_score(self, results: pa.Table) -> pa.Table:
        """Add a dummy ``_relevance_score`` column when LanceDB expects one.

        :param results: Arrow table of search hits.
        :return: The same table, with a relevance column if missing.
        """
        if "_relevance_score" in results.column_names:
            return results
        scores = pa.array([1.0] * len(results), type=pa.float32())
        return results.append_column("_relevance_score", scores)

    def rerank_vector(self, query: str, vector_results: pa.Table) -> pa.Table:
        """Return vector hits unchanged aside from a dummy relevance score.

        :param query: Original search query (unused).
        :param vector_results: Vector search hits.
        :return: ``vector_results`` with a relevance column.
        """
        return self.attach_relevance_score(vector_results)

    def rerank_fts(self, query: str, fts_results: pa.Table) -> pa.Table:
        """Return full-text hits unchanged aside from a dummy relevance score.

        :param query: Original search query (unused).
        :param fts_results: Full-text search hits.
        :return: ``fts_results`` with a relevance column.
        """
        return self.attach_relevance_score(fts_results)

    def rerank_hybrid(
        self, query: str, vector_results: pa.Table, fts_results: pa.Table
    ) -> pa.Table:
        """Merge vector and FTS hits without loading a reranker model.

        :param query: Original search query (unused).
        :param vector_results: Vector search hits.
        :param fts_results: Full-text search hits.
        :return: Deduplicated combined hits with a relevance column.
        """
        combined = self.merge_results(vector_results, fts_results)
        return self.attach_relevance_score(combined)


@pytest.fixture(autouse=True)
def identity_colbert_reranker(monkeypatch):
    """Patch ColbertReranker so LanceDBDocStore tests skip model download.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    import lancedb.rerankers.colbert as colbert_module

    monkeypatch.setattr(colbert_module, "ColbertReranker", IdentityReranker)


def test_identity_reranker_adds_relevance_score():
    """IdentityReranker must add a relevance column without loading ColBERT."""
    table = pa.table({"document": ["alpha", "beta"]})
    reranker = IdentityReranker()
    ranked = reranker.rerank_vector("query", table)
    assert "_relevance_score" in ranked.column_names
    assert len(ranked) == 2


# Partitioning tests
def test_lancedb_partitioning_append():
    """Test LanceDBDocStore append with partitioning."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_append",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        # Add documents to different partitions
        store.append("Python tutorial", partition="tutorials")
        store.append("Python reference", partition="reference")
        store.append("Default document")  # Should go to default partition

        # Retrieve from specific partition
        tutorial_results = store.retrieve(
            "Python", n_results=5, partitions=["tutorials"]
        )
        assert len(tutorial_results) >= 1
        assert "tutorial" in tutorial_results[0].lower()

        # Retrieve from all partitions
        all_results = store.retrieve("Python", n_results=5)
        assert len(all_results) >= 2

        # Clean up
        store.reset()


def test_lancedb_partitioning_extend_single_partition():
    """Test LanceDBDocStore extend with single partition."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_extend_single",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        documents = [
            "Python tutorial part 1",
            "Python tutorial part 2",
            "Python tutorial part 3",
        ]
        store.extend(documents, partition="tutorials")

        # Retrieve from tutorials partition
        results = store.retrieve("Python", n_results=5, partitions=["tutorials"])
        assert len(results) >= 3

        # Clean up
        store.reset()


def test_lancedb_partitioning_extend_multiple_partitions():
    """Test LanceDBDocStore extend with multiple partitions."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_extend_multi",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        documents = [
            "Python tutorial",
            "Python reference",
            "Python API docs",
        ]
        partitions = ["tutorials", "reference", "api_docs"]
        store.extend(documents, partitions=partitions)

        # Retrieve from specific partition
        tutorial_results = store.retrieve(
            "Python", n_results=5, partitions=["tutorials"]
        )
        assert len(tutorial_results) >= 1
        assert "tutorial" in tutorial_results[0].lower()

        # Retrieve from multiple partitions
        multi_results = store.retrieve(
            "Python", n_results=5, partitions=["tutorials", "reference"]
        )
        assert len(multi_results) >= 2

        # Clean up
        store.reset()


def test_lancedb_partitioning_extend_partitions_length_mismatch():
    """Test that extend raises error when partitions length doesn't match documents."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_extend_error",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        documents = ["Doc 1", "Doc 2", "Doc 3"]
        partitions = ["partition1", "partition2"]  # Wrong length

        with pytest.raises(ValueError, match="Length of partitions must match"):
            store.extend(documents, partitions=partitions)

        # Clean up
        store.reset()


def test_lancedb_partitioning_retrieve_all_partitions():
    """Test retrieving from all partitions when partitions=None."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_retrieve_all",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        store.append("Tutorial content", partition="tutorials")
        store.append("Reference content", partition="reference")
        store.append("API content", partition="api_docs")

        # Retrieve from all partitions (partitions=None)
        all_results = store.retrieve("content", n_results=10)
        assert len(all_results) >= 3

        # Clean up
        store.reset()


def test_lancedb_partitioning_default_partition():
    """Test that documents without partition go to default partition."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_default",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
            default_partition="default",
        )
        store.reset()

        store.append("Document without partition")

        # Should be in default partition
        default_results = store.retrieve(
            "Document", n_results=5, partitions=["default"]
        )
        assert len(default_results) >= 1

        # Clean up
        store.reset()


def test_lancedb_partitioning_list_partitions():
    """Test list_partitions helper method."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_list",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        store.append("Doc 1", partition="tutorials")
        store.append("Doc 2", partition="reference")
        store.append("Doc 3", partition="api_docs")

        partitions = store.list_partitions()
        assert "tutorials" in partitions
        assert "reference" in partitions
        assert "api_docs" in partitions

        # Clean up
        store.reset()


def test_lancedb_partitioning_list_partitions_not_enabled():
    """Test that list_partitions raises error when partitioning not enabled."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_list_error",
            storage_path=Path(temp_dir),
            enable_partitioning=False,
        )
        store.reset()

        with pytest.raises(ValueError, match="Partitioning is not enabled"):
            store.list_partitions()

        # Clean up
        store.reset()


def test_lancedb_partitioning_reset_partition():
    """Test reset_partition helper method."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_reset",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        store.append("Tutorial 1", partition="tutorials")
        store.append("Tutorial 2", partition="tutorials")
        store.append("Reference 1", partition="reference")

        # Reset tutorials partition
        store.reset_partition("tutorials")

        # Tutorials should be empty
        tutorial_results = store.retrieve(
            "Tutorial", n_results=5, partitions=["tutorials"]
        )
        assert len(tutorial_results) == 0

        # Reference should still exist
        reference_results = store.retrieve(
            "Reference", n_results=5, partitions=["reference"]
        )
        assert len(reference_results) >= 1

        # Clean up
        store.reset()


def test_lancedb_partitioning_get_partition_count():
    """Test get_partition_count helper method."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_count",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        store.append("Tutorial 1", partition="tutorials")
        store.append("Tutorial 2", partition="tutorials")
        store.append("Reference 1", partition="reference")

        assert store.get_partition_count("tutorials") == 2
        assert store.get_partition_count("reference") == 1

        # Clean up
        store.reset()


def test_lancedb_partitioning_schema_migration_error():
    """Test that enabling partitioning on existing table raises error."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create table without partitioning
        store1 = LanceDBDocStore(
            table_name="test_lancedb_partition_migration",
            storage_path=Path(temp_dir),
            enable_partitioning=False,
        )
        store1.reset()
        store1.append("Existing document")

        # Try to open with partitioning enabled
        with pytest.raises(ValueError, match="does not have partition field"):
            LanceDBDocStore(
                table_name="test_lancedb_partition_migration",
                storage_path=Path(temp_dir),
                enable_partitioning=True,
            )

        # Clean up
        store1.reset()


def test_lancedb_partitioning_contains():
    """Test __contains__ method with partitioning enabled."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_contains",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        document = "Test document for contains"
        store.append(document, partition="tutorials")

        assert document in store
        assert "Non-existent document" not in store

        # Clean up
        store.reset()
