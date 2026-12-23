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
def test_lancedb_partitioning_append_and_retrieve_all_partitions():
    """append routes docs to partitions; retrieve without partitions sees them all."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_append",
            storage_path=Path(temp_dir),
            enable_partitioning=True,
        )
        store.reset()

        # Add documents to different partitions (and one to the default)
        store.append("Python tutorial", partition="tutorials")
        store.append("Python reference", partition="reference")
        store.append("Default document")  # Should go to default partition

        # Retrieve from specific partition
        tutorial_results = store.retrieve(
            "Python", n_results=5, partitions=["tutorials"]
        )
        assert len(tutorial_results) >= 1
        assert "tutorial" in tutorial_results[0].lower()

        # Retrieve from all partitions (partitions=None)
        all_results = store.retrieve("Python", n_results=5)
        assert len(all_results) >= 2

        # Clean up
        store.reset()


def test_lancedb_partitioning_extend_single_and_multiple_partitions():
    """extend writes one batch to one partition, or per-doc partition lists."""
    with tempfile.TemporaryDirectory() as temp_dir:
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_extend",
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
        results = store.retrieve("Python", n_results=5, partitions=["tutorials"])
        assert len(results) >= 3

        # Per-document partitions via the partitions list
        multi_docs = [
            "Python tutorial",
            "Python reference",
            "Python API docs",
        ]
        partitions = ["tutorials", "reference", "api_docs"]
        store.extend(multi_docs, partitions=partitions)

        tutorial_results = store.retrieve(
            "Python", n_results=5, partitions=["tutorials"]
        )
        assert len(tutorial_results) >= 1
        assert "tutorial" in tutorial_results[0].lower()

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


def test_lancedb_partitioning_list_and_count_partitions():
    """list_partitions and get_partition_count report partition contents."""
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

        assert store.get_partition_count("tutorials") == 1
        assert store.get_partition_count("reference") == 1
        assert store.get_partition_count("api_docs") == 1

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


def test_lancedb_partitioning_schema_migration_error():
    """Partitioning misconfiguration raises clear errors."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Opening without partitioning disables the partition helpers
        store = LanceDBDocStore(
            table_name="test_lancedb_partition_config_errors",
            storage_path=Path(temp_dir),
            enable_partitioning=False,
        )
        store.reset()

        with pytest.raises(ValueError, match="Partitioning is not enabled"):
            store.list_partitions()

        store.reset()

        # Enabling partitioning on an existing non-partitioned table raises
        unpartitioned = LanceDBDocStore(
            table_name="test_lancedb_partition_migration",
            storage_path=Path(temp_dir),
            enable_partitioning=False,
        )
        unpartitioned.reset()
        unpartitioned.append("Existing document")

        with pytest.raises(ValueError, match="does not have partition field"):
            LanceDBDocStore(
                table_name="test_lancedb_partition_migration",
                storage_path=Path(temp_dir),
                enable_partitioning=True,
            )

        # Clean up
        unpartitioned.reset()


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
