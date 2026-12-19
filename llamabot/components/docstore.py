"""Generic document store for LlamaBot.

The interface that we need is implemented here:

- append,
- extend,
- retrieve

LanceDB is a great default choice because of its simplicity and FOSS nature.
Hence we use it by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import slugify

if TYPE_CHECKING:
    import numpy as np


SENTENCE_TRANSFORMER_CACHE: dict[str, Any] = {}


def shared_sentence_transformer(model_name: str) -> Any:
    """Return a process-wide sentence transformer for one model name.

    Constructing ``SentenceTransformer`` reloads the same weights for every
    store. Stores that use one model share a single instance so opening a
    second store does not load the model again. Embedding results are unchanged.

    :param model_name: Sentence-transformers model name.
    :return: Loaded transformer, reused on later calls with the same name.
    :raises ImportError: If sentence-transformers is not installed.
    """
    cached = SENTENCE_TRANSFORMER_CACHE.get(model_name)
    if cached is not None:
        return cached

    from sentence_transformers import SentenceTransformer

    transformer = SentenceTransformer(model_name)
    SENTENCE_TRANSFORMER_CACHE[model_name] = transformer
    return transformer


def new_unique_documents(
    documents: list[str], existing_records: list[str]
) -> list[str]:
    """Return the documents that are not stored yet, each listed once.

    A batch can repeat a document (for example, identical chunks from
    different files). Only its first copy is kept, so ``extend`` does not
    store the same text twice.

    :param documents: Documents to add, possibly with repeats.
    :param existing_records: Documents already in the store.
    :return: New documents in their original order, without repeats.
    """
    existing = set(existing_records)
    return [
        document for document in dict.fromkeys(documents) if document not in existing
    ]


class AbstractDocumentStore:
    """Abstract document store for LlamaBot."""

    def __init__(self):
        raise NotImplementedError()

    def append(self, document: str):
        """Append a document to the store.

        :param document: The document to append.
        :raises NotImplementedError: If the document store is not implemented.
        """
        raise NotImplementedError()

    def extend(self, documents: list[str]):
        """Extend a list of documents to the store.

        :param documents: The documents to append.
        :raises NotImplementedError: If the document store is not implemented.
        """
        raise NotImplementedError()

    def retrieve(self, query: str, n_results: int = 10) -> list[str]:
        """Retrieve a list of documents from the store.

        :param query: The query to make of the documents.
        :param n_results: The number of results to retrieve.
        :raises NotImplementedError: If the document store is not implemented.
        """
        raise NotImplementedError()

    def reset(self):
        """Reset the document store.

        :raises NotImplementedError: If the document store is not implemented.
        """
        raise NotImplementedError()


# NOTE: 11 May 2025 -- ChromaDB's dependency chain
# is introducing difficulties for me here.
# I have opted to remove support for it temporarily until later notice.
#
# class ChromaDBDocStore(AbstractDocumentStore):
#     """A document store for LlamaBot that wraps around ChromaDB."""

#     def __init__(
#         self,
#         collection_name: str,
#         storage_path: Path = Path.home() / ".llamabot" / "chroma.db",
#     ):
#         try:
#             import chromadb
#         except ImportError:
#             raise ImportError(
#                 "ChromaDB is required for ChromaDBDocStore. "
#                 "Please `pip install llamabot[rag]` to use the ChromaDB document store."
#             )

#         collection_name = slugify.slugify(collection_name, separator="-")

#         client = chromadb.PersistentClient(path=str(storage_path))
#         collection = client.create_collection(collection_name, get_or_create=True)

#         self.storage_path = storage_path
#         self.client = client
#         self.collection = collection
#         self.collection_name = collection_name
#         self.existing_records = collection.get()

#     def __post_add_documents__(self):
#         """Execute code after adding documents to the store."""
#         pass

#     def append(
#         self,
#         document: str,
#         metadata: Optional[dict] = None,
#         embedding: Optional[list[float]] = None,
#     ):
#         """Append a document to the store.

#         By default, the documents will be automatically embedded
#         using the default embedder that is set in the ChromaDB client.
#         However, there may be cases where we want to pre-compute the embeddings
#         and pass them into the store, e.g. when adding documents in parallel.
#         In this case, we can pass the pre-computed embeddings into the store.
#         Use `append` to do single adds, and `extend` to do bulk adds.

#         :param document: The document to append.
#         :param metadata: The metadata to append.
#         :param embedding: The embedding to append, optional
#         """
#         doc_id = sha256(document.encode()).hexdigest()
#         self.collection.add(
#             documents=document,
#             ids=doc_id,
#             metadatas=metadata,
#             embeddings=embedding,
#         )

#     def extend(
#         self,
#         documents: list[str],
#         metadatas: Optional[list[dict]] = None,
#         embeddings: Optional[list[list[float]]] = None,
#     ):
#         """Extend the document store.

#         This is effectively a bulk add of documents.
#         See the docstring for `append` for more details.

#         :param documents: Iterable of documents.
#         :param metadatas: Iterable of metadatas.
#         :param embeddings: Iterable of pre-computed embeddings.
#         """
#         # Compute doc_id
#         ids = [sha256(doc.encode()).hexdigest() for doc in documents]

#         # Check that the lengths of the lists are the same
#         if metadatas is not None and len(documents) != len(metadatas):
#             raise ValueError(
#                 "The lengths of the documents and metadatas must be the same."
#             )
#         if embeddings is not None and len(documents) != len(embeddings):
#             raise ValueError(
#                 "The lengths of the documents and embeddings must be the same."
#             )

#         self.collection.add(
#             ids=ids,
#             documents=documents,
#             metadatas=metadatas,
#             embeddings=embeddings,
#         )

#     def retrieve(self, query: str, n_results: int = 10) -> list[str]:
#         """Retrieve documents from the store.

#         :param query: The query to use to retrieve documents.
#         """
#         try:
#             import chromadb
#         except ImportError:
#             raise ImportError(
#                 "ChromaDB is required for ChromaDBDocStore. "
#                 "Please `pip install llamabot[rag]` to use the ChromaDB document store."
#             )

#         # Use Vectordb to get documents.
#         results: chromadb.QueryResult = self.collection.query(
#             query_texts=query, n_results=n_results
#         )
#         vectordb_documents: list[str] = results["documents"][0]
#         return vectordb_documents

#     def reset(self):
#         """Reset the document store."""
#         self.client.delete_collection(self.collection_name)
#         self.collection = self.client.create_collection(
#             self.collection_name, get_or_create=True
#         )


class LanceDBDocStore(AbstractDocumentStore):
    """A document store for LlamaBot that wraps around LanceDB.

    Supports optional partitioning to organize documents into logical groups.
    When partitioning is enabled, documents can be assigned to partitions and
    retrieval can be filtered by partition. This is useful for organizing
    documents by source, category, or any other logical grouping.

    :param table_name: Name of the table to create or open.
    :param storage_path: Path to the LanceDB storage directory.
    :param embedding_registry: Registry name for the embedding function.
    :param embedding_model: Model name for the embedding function.
    :param auto_create_fts_index: Whether to automatically create a full-text
        search index on the document field.
    :param enable_partitioning: If True, enables partitioning support. When enabled,
        documents must be assigned to partitions and retrieval can be filtered by
        partition. Cannot be enabled on existing tables without partition field.
    :param default_partition: Default partition name to use when partition is not
        specified and partitioning is enabled.
    :raises ValueError: If partitioning is enabled on an existing table that
        doesn't have a partition field. Use `.reset()` to recreate the table.
    """

    def __init__(
        self,
        table_name: str,
        storage_path: Path = Path.home() / ".llamabot" / "lancedb",
        embedding_registry: str = "sentence-transformers",
        embedding_model: str = "minishlab/potion-base-8M",
        auto_create_fts_index: bool = True,
        enable_partitioning: bool = False,
        default_partition: str = "default",
    ):
        try:
            import lancedb
            from lancedb.embeddings import EmbeddingFunctionRegistry, get_registry
            from lancedb.pydantic import LanceModel, Vector
            from lancedb.rerankers.colbert import ColbertReranker
        except ImportError:
            raise ImportError(
                "LanceDB is required for LanceDBDocStore. "
                "Please `pip install llamabot[rag]` to use the LanceDB document store."
            )

        registry: EmbeddingFunctionRegistry = get_registry()
        self.embedding_func = registry.get(embedding_registry).create(
            name=embedding_model, trust_remote_code=True
        )

        # Store partitioning configuration
        self.enable_partitioning = enable_partitioning
        self.default_partition = default_partition

        # Track operations for automatic optimization
        # LanceDB recommends optimizing after 20+ operations or 100k+ records
        self._operation_count = 0
        self._optimize_threshold = 20

        # Conditionally add partition field to schema
        if enable_partitioning:

            class DocstoreEntry(LanceModel):
                """LanceDB DocumentStore Entry with partitioning."""

                document: str = self.embedding_func.SourceField()
                vector: Vector(self.embedding_func.ndims()) = (
                    self.embedding_func.VectorField()
                )
                partition: str

        else:

            class DocstoreEntry(LanceModel):
                """LanceDB DocumentStore Entry."""

                document: str = self.embedding_func.SourceField()
                vector: Vector(self.embedding_func.ndims()) = (
                    self.embedding_func.VectorField()
                )

        table_name = slugify.slugify(table_name, separator="-")

        self.schema = DocstoreEntry
        self.table_name = table_name
        storage_path.mkdir(parents=True, exist_ok=True)  # Ensure storage path exists
        self.db = lancedb.connect(storage_path)

        # Check if table exists and handle schema migration
        table_exists = table_name in self.db.table_names()
        if table_exists and enable_partitioning:
            # Try to open the table to check if it has partition field
            try:
                existing_table = self.db.open_table(table_name)
                # Check schema by trying to query with partition field
                # This will fail if partition field doesn't exist
                try:
                    existing_table.search().where("partition = 'test'").limit(
                        1
                    ).to_list()
                except (Exception, ValueError) as e:
                    # Check if error is related to missing partition field
                    error_msg = str(e).lower()
                    if (
                        "partition" in error_msg
                        or "column" in error_msg
                        or "field" in error_msg
                    ):
                        # Table exists but doesn't have partition field
                        raise ValueError(
                            f"Table '{table_name}' exists but does not have partition field. "
                            "To enable partitioning, please reset the table using `.reset()` "
                            "or create a new table with a different name."
                        ) from e
                    # Re-raise if it's a different error
                    raise
                self.table = existing_table
            except ValueError as e:
                if "does not have partition field" in str(e):
                    raise
                # Table might not exist or other error, create it
                self.table = self.db.create_table(table_name, schema=self.schema)
        else:
            try:
                self.table = self.db.open_table(table_name)
            except Exception:
                self.table = self.db.create_table(table_name, schema=self.schema)

        try:
            self.existing_records = [
                item.document
                for item in self.table.search().limit(None).to_pydantic(self.schema)
            ]
        except ValueError:
            self.existing_records = []

        if auto_create_fts_index:
            # NOTE: Using LanceDB's native FTS implementation instead of Tantivy
            # for better performance and incremental indexing capabilities
            self.table.create_fts_index(
                field_names="document", replace=True, use_tantivy=False
            )

        self.reranker = ColbertReranker(column="document")

    def __contains__(self, other: str) -> bool:
        """Returns boolean whether the 'other' document is in the store.

        :param other: The document to search for.
        :return: True if the document is in the store, False otherwise.
        """
        all_items = self.table.search().limit(None).to_pydantic(self.schema)
        texts = set([item.document for item in all_items])
        return other in texts

    def append(
        self,
        document: str,
        partition: str | None = None,
    ):
        """Append a document to the store.

        :param document: The document to append.
        :param partition: Optional partition name. If partitioning is enabled and
            not provided, defaults to `default_partition`. Ignored if partitioning
            is disabled.
        """
        # Avoid duplication of documents in LanceDB.

        # Create document entry
        if self.enable_partitioning:
            partition_name = (
                partition if partition is not None else self.default_partition
            )
            document_to_add = {"document": document, "partition": partition_name}
        else:
            document_to_add = {"document": document}

        if document not in self.existing_records:
            self.table.add([document_to_add])
            self.existing_records.append(document)
            self._operation_count += 1
            self._maybe_optimize()

    def extend(
        self,
        documents: list[str],
        partition: str | None = None,
        partitions: list[str] | None = None,
    ):
        """Extend a list of documents to the store.

        When partitioning is enabled, you can assign documents to partitions in two ways:

        1. **Single partition for all documents**: Use `partition` parameter to assign
           all documents to the same partition.

           Example:
               ``store.extend(["doc1", "doc2"], partition="tutorials")``

        2. **One partition per document**: Use `partitions` parameter to assign each
           document to its corresponding partition. The list must be the same length
           as documents.

           Example:
               ``store.extend(["doc1", "doc2"], partitions=["tutorials", "reference"])``

        If neither `partition` nor `partitions` is provided and partitioning is enabled,
        all documents will be assigned to the default partition.

        :param documents: The documents to append.
        :param partition: Optional partition name for all documents. Ignored if
            `partitions` is provided. If partitioning is enabled and neither parameter
            is provided, defaults to `default_partition`.
        :param partitions: Optional list of partition names, one per document.
            Must be same length as documents if provided. Takes precedence over
            `partition` parameter.
        :raises ValueError: If `partitions` length doesn't match `documents` length.
        """
        if self.enable_partitioning:
            if partitions is not None:
                if len(partitions) != len(documents):
                    raise ValueError(
                        "Length of partitions must match length of documents."
                    )
                partition_list = partitions
            elif partition is not None:
                partition_list = [partition] * len(documents)
            else:
                partition_list = [self.default_partition] * len(documents)
        else:
            partition_list = [None] * len(documents)

        stuff_to_add = []
        added_documents = []
        seen = set(self.existing_records)
        for i, doc in enumerate(documents):
            # Skip documents already stored or repeated earlier in this batch
            if doc in seen:
                continue
            seen.add(doc)

            # Create document entry
            if self.enable_partitioning:
                entry = {"document": doc, "partition": partition_list[i]}
            else:
                entry = {"document": doc}
            stuff_to_add.append(entry)
            added_documents.append(doc)

        # Use add instead of merge_insert to avoid schema conflicts
        if stuff_to_add:
            self.table.add(stuff_to_add)
            self.existing_records.extend(added_documents)
            # Count as one operation (batch insert)
            self._operation_count += 1
            self._maybe_optimize()

    def retrieve(
        self, query: str, n_results: int = 10, partitions: list[str] | None = None
    ) -> list[str]:
        """Retrieve a list of documents from the store.

        When partitioning is enabled, you can filter results by partition:

        - Provide a list of partition names to search only those partitions
        - Provide `None` (default) to search across all partitions
        - This parameter is ignored if partitioning is disabled

        :param query: The query to use to retrieve documents.
        :param n_results: The number of results to retrieve.
        :param partitions: Optional list of partition names to search. If None and
            partitioning enabled, searches all partitions. Ignored if partitioning
            disabled.
        :return: A list of documents.
        """
        search_query = self.table.search(query, query_type="auto")

        # Apply partition filtering if partitioning is enabled
        if self.enable_partitioning and partitions is not None:
            if len(partitions) == 1:
                where_clause = f"partition = '{partitions[0]}'"
            else:
                # Build IN clause for multiple partitions
                partition_list = "', '".join(partitions)
                where_clause = f"partition IN ('{partition_list}')"
            search_query = search_query.where(where_clause)

        results = (
            search_query.rerank(self.reranker).limit(n_results).to_pydantic(self.schema)
        )
        return [r.document for r in results]

    def list_partitions(self) -> list[str]:
        """List all available partition names.

        :return: List of partition names.
        :raises ValueError: If partitioning is not enabled.
        """
        if not self.enable_partitioning:
            raise ValueError("Partitioning is not enabled for this document store.")

        # Query all records and get distinct partition values
        all_items = self.table.search().limit(None).to_pydantic(self.schema)
        partitions = set()
        for item in all_items:
            if hasattr(item, "partition"):
                partitions.add(item.partition)
        return sorted(list(partitions))

    def reset_partition(self, partition: str):
        """Reset a specific partition by deleting all documents in it.

        :param partition: The partition name to reset.
        :raises ValueError: If partitioning is not enabled.
        """
        if not self.enable_partitioning:
            raise ValueError("Partitioning is not enabled for this document store.")

        # Query to find which documents are in this partition before deleting
        partition_items = (
            self.table.search()
            .where(f"partition = '{partition}'")
            .limit(None)
            .to_pydantic(self.schema)
        )
        partition_docs = {item.document for item in partition_items}

        # Delete all documents with this partition
        self.table.delete(f"partition = '{partition}'")

        # Update existing_records by removing documents from this partition
        self.existing_records = [
            doc for doc in self.existing_records if doc not in partition_docs
        ]
        # Count delete as an operation
        self._operation_count += 1
        self._maybe_optimize()

    def get_partition_count(self, partition: str) -> int:
        """Get the count of documents in a specific partition.

        :param partition: The partition name.
        :return: Number of documents in the partition.
        :raises ValueError: If partitioning is not enabled.
        """
        if not self.enable_partitioning:
            raise ValueError("Partitioning is not enabled for this document store.")

        # Query all records in this partition
        partition_items = (
            self.table.search()
            .where(f"partition = '{partition}'")
            .limit(None)
            .to_pydantic(self.schema)
        )
        return len(list(partition_items))

    def _maybe_optimize(self):
        """Optimize the table if operation count exceeds threshold.

        LanceDB recommends optimizing after 20+ operations or 100k+ records
        to maintain optimal performance.
        """
        if self._operation_count >= self._optimize_threshold:
            try:
                self.table.optimize()
                self._operation_count = 0  # Reset counter after optimization
            except Exception:
                # Silently fail if optimization errors occur
                # (e.g., FTS index not ready yet)
                pass

    def optimize(self):
        """Manually optimize the table for better performance.

        This method performs compaction, pruning, and index optimization.
        LanceDB recommends calling this periodically, especially after
        adding or modifying many records (e.g., after 20+ operations or 100k+ records).
        """
        self.table.optimize()
        self._operation_count = 0  # Reset counter after manual optimization

    def reset(self):
        """Reset the document store."""
        self.db.drop_table(self.table_name)
        self.table = self.db.create_table(self.table_name, schema=self.schema)
        self.existing_records = []
        self._operation_count = 0


class BM25DocStore(AbstractDocumentStore):
    """In-memory BM25-based retrieval document store."""

    def __init__(self):
        self.documents: list = []

    def __post_add_documents__(self):
        """Execute code after adding documents to the store."""

    def append(self, document: str):
        """Append a document to the store.

        :param document: The document to append.
        """
        self.documents.append(document)

    def extend(self, documents: list[str]):
        """Extend a list of documents to the store.

        :param documents: The documents to append.
        """
        self.documents.extend(documents)

    def retrieve(self, query: str, n_results: int = 10) -> list[str]:
        """Retrieve documents from the store.

        :param query: The query to use to retrieve documents.
        :param n_results: The number of results to retrieve.
        :return: A list of documents.
        """

        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError(
                "rank_bm25 is required for BM25DocStore. "
                "Please install it with `pip install llamabot[rag]`"
            )

        # Use BM25 to get documents.
        tokenized_docs = [doc.split() for doc in self.documents]
        search_engine = BM25Okapi(tokenized_docs)
        docs: list[str] = search_engine.get_top_n(
            query.split(), self.documents, n=n_results
        )
        return docs

    def reset(self):
        """Reset the document store."""
        self.documents = []


class TurboVecDocStore(AbstractDocumentStore):
    """A document store backed by turbovec's IdMapIndex for fast ANN search.

    Uses turbovec's TurboQuant algorithm for compressed vector storage
    and SIMD-accelerated search. Embeddings are generated via
    sentence-transformers (same default model as LanceDBDocStore).

    This store is a good choice when memory efficiency and search speed
    matter more than hybrid (vector + full-text) search. For hybrid
    search, use LanceDBDocStore instead.

    :param table_name: Name used for the persisted index files.
    :param storage_path: Directory where index and document files are stored.
    :param embedding_model: Sentence-transformers model name for embeddings.
    :param bit_width: Quantization bit width (2 or 4). Higher = better recall,
        more memory. Default 4.
    :raises ImportError: If turbovec or sentence-transformers is not installed.
    """

    def __init__(
        self,
        table_name: str,
        storage_path: Path = Path.home() / ".llamabot" / "turbovec",
        embedding_model: str = "minishlab/potion-base-8M",
        bit_width: int = 4,
    ):
        try:
            from turbovec import IdMapIndex
        except ImportError:
            raise ImportError(
                "turbovec is required for TurboVecDocStore. "
                "Please `pip install turbovec` to use the TurboVec document store."
            )

        try:
            self.embedder = shared_sentence_transformer(embedding_model)
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for TurboVecDocStore. "
                "Please `pip install llamabot[rag]` to use the TurboVec document store."
            )

        self.embedding_model_name = embedding_model
        self.dim = self.embedder.get_sentence_embedding_dimension()

        table_name = slugify.slugify(table_name, separator="-")
        self.table_name = table_name
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.index_path = self.storage_path / f"{table_name}.tvim"
        self.docs_path = self.storage_path / f"{table_name}.json"

        self.bit_width = bit_width
        self.next_id: int = 1

        if self.index_path.exists() and self.docs_path.exists():
            self.index = IdMapIndex.load(str(self.index_path))
            with open(self.docs_path) as f:
                persisted = json.load(f)
            self.id_to_doc: dict[int, str] = {
                int(k): v for k, v in persisted["id_to_doc"].items()
            }
            self.existing_records: list[str] = persisted.get("existing_records", [])
            self.next_id = persisted.get("next_id", 1)
        else:
            self.index = IdMapIndex(dim=self.dim, bit_width=bit_width)
            self.id_to_doc: dict[int, str] = {}
            self.existing_records: list[str] = []

    def _persist(self):
        """Write the index and document map to disk."""
        self.index.write(str(self.index_path))
        with open(self.docs_path, "w") as f:
            json.dump(
                {
                    "id_to_doc": {str(k): v for k, v in self.id_to_doc.items()},
                    "existing_records": self.existing_records,
                    "next_id": self.next_id,
                },
                f,
            )

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into float32 vectors.

        :param texts: Texts to embed.
        :return: Float32 numpy array of shape (len(texts), dim).
        """
        import numpy as np

        vectors = self.embedder.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def __contains__(self, other: str) -> bool:
        """Check whether a document is in the store.

        :param other: The document to search for.
        :return: True if the document is in the store.
        """
        return other in self.existing_records

    def append(self, document: str):
        """Append a document to the store.

        :param document: The document to append.
        """
        if document in self.existing_records:
            return

        vector = self._embed([document])
        import numpy as np

        doc_id = np.array([self.next_id], dtype=np.uint64)
        self.index.add_with_ids(vector, doc_id)
        self.id_to_doc[self.next_id] = document
        self.existing_records.append(document)
        self.next_id += 1
        self._persist()

    def extend(self, documents: list[str]):
        """Extend the store with a list of documents.

        :param documents: The documents to append.
        """
        new_docs = new_unique_documents(documents, self.existing_records)
        if not new_docs:
            return

        vectors = self._embed(new_docs)
        import numpy as np

        ids = np.array(
            list(range(self.next_id, self.next_id + len(new_docs))), dtype=np.uint64
        )
        self.index.add_with_ids(vectors, ids)

        for i, doc in enumerate(new_docs):
            self.id_to_doc[int(ids[i])] = doc
            self.existing_records.append(doc)

        self.next_id += len(new_docs)
        self._persist()

    def retrieve(self, query: str, n_results: int = 10) -> list[str]:
        """Retrieve documents from the store using vector similarity.

        :param query: The query to use to retrieve documents.
        :param n_results: The number of results to retrieve.
        :return: A list of documents ranked by relevance.
        """
        if not self.id_to_doc:
            return []

        query_vector = self._embed([query])
        k = min(n_results, len(self.id_to_doc))
        scores, ids = self.index.search(query_vector, k=k)

        result_ids = ids[0]
        return [
            self.id_to_doc[int(doc_id)]
            for doc_id in result_ids
            if int(doc_id) in self.id_to_doc
        ]

    def reset(self):
        """Reset the document store, clearing all data."""
        from turbovec import IdMapIndex

        self.index = IdMapIndex(dim=self.dim, bit_width=self.bit_width)
        self.id_to_doc = {}
        self.existing_records = []
        self.next_id = 1
        self._persist()


def reciprocal_rank_fusion(ranked_id_lists: list[list[int]], k: int = 60) -> list[int]:
    """Fuse ranked document-id lists with reciprocal rank fusion.

    :param ranked_id_lists: Each list is document ids in rank order (best first).
    :param k: RRF constant. 60 is the usual default.
    :return: Document ids sorted by fused score, highest first.
    """
    scores: dict[int, float] = {}
    for ranked_ids in ranked_id_lists:
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [item[0] for item in sorted(scores.items(), key=lambda item: -item[1])]


def embedding_values(vector: Any) -> list[float]:
    """Convert an embedding vector to a list of floats.

    Accepts a 1-d sequence, a numpy array, or a 2-d array whose first row is
    the vector. Stores call this so they do not depend on numpy at import time.

    :param vector: Embedding produced by an encode() method.
    :return: One-dimensional list of floats.
    """
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    if vector and isinstance(vector[0], (list, tuple)):
        vector = vector[0]
    return [float(value) for value in vector]


def float_array_sql(vector: list[float]) -> str:
    """Render a float vector as a DuckDB/SQL array literal.

    :param vector: Embedding values.
    :return: SQL array literal such as ``[0.1, 0.2]``.
    """
    return "[" + ", ".join(repr(float(value)) for value in vector) + "]"


def alphanumeric_tokens(query: str) -> list[str]:
    """Split a query into alphanumeric tokens, dropping quotes and punctuation.

    :param query: User query string.
    :return: Tokens in order of appearance. Empty when nothing alphanumeric remains.
    """
    tokens: list[str] = []
    current: list[str] = []
    for char in query:
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def fts5_match_query(query: str) -> str | None:
    """Turn a free-text query into an FTS5 MATCH expression.

    Tokens are quoted so punctuation in the original query cannot break MATCH
    syntax. Tokens are OR-combined so a multi-word query still hits documents
    that contain any of the words.

    :param query: User query string.
    :return: FTS5 MATCH string, or None when the query has no alphanumeric tokens.
    """
    tokens = alphanumeric_tokens(query)
    if not tokens:
        return None
    return " OR ".join(f'"{token}"' for token in tokens)


def connect_sqlite_with_vec(db_path: Path) -> Any:
    """Open a SQLite connection with the sqlite-vec extension loaded.

    Tries the standard library ``sqlite3`` module first when the connection
    exposes ``enable_load_extension``. If that build cannot load extensions,
    falls back to ``sqlean.py`` (imported as ``sqlean``), a pip-installable
    sqlite3 drop-in that can. Neither path requires a system SQLite or
    Homebrew install.

    :param db_path: Path to the SQLite database file.
    :return: Open connection with sqlite-vec loaded.
    :raises ImportError: If sqlite-vec is missing, or neither sqlite3 nor
        sqlean.py can load extensions.
    """
    try:
        import sqlite_vec
    except ImportError as exc:
        raise ImportError(
            "sqlite-vec is required for SQLiteVecDocStore. "
            "Please `pip install llamabot[sqlite-vec]` to use the SQLite vector "
            "document store."
        ) from exc

    errors: list[str] = []

    def load_on(connect_fn: Any, label: str) -> Any:
        """Connect and load sqlite-vec, or raise if extension loading fails.

        :param connect_fn: ``sqlite3.connect``-compatible callable.
        :param label: Name used in error messages.
        :return: Connection with sqlite-vec loaded.
        """
        connection = connect_fn(str(db_path))
        if not hasattr(connection, "enable_load_extension"):
            connection.close()
            raise RuntimeError(
                f"{label} has no enable_load_extension; this SQLite build "
                "cannot load sqlite-vec"
            )
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
        return connection

    import sqlite3 as stdlib_sqlite3

    try:
        return load_on(stdlib_sqlite3.connect, "stdlib sqlite3")
    except Exception as exc:
        errors.append(f"stdlib sqlite3: {exc}")

    try:
        import sqlean
    except ImportError as exc:
        errors.append(f"sqlean.py is not installed: {exc}")
        raise ImportError(
            "SQLiteVecDocStore needs a SQLite connection that can load "
            "extensions (for sqlite-vec). This Python's stdlib sqlite3 cannot "
            "load extensions, and sqlean.py is not installed. "
            "Install with `pip install llamabot[sqlite-vec]` (includes "
            "sqlean.py, a pip-installable sqlite3 drop-in with extension "
            "loading). No system SQLite or Homebrew install is required. "
            f"Details: {'; '.join(errors)}"
        ) from exc

    try:
        return load_on(sqlean.connect, "sqlean.py")
    except Exception as exc:
        errors.append(f"sqlean.py: {exc}")
        raise ImportError(
            "SQLiteVecDocStore could not load the sqlite-vec extension with "
            "stdlib sqlite3 or sqlean.py. "
            "Install with `pip install llamabot[sqlite-vec]`. "
            f"Details: {'; '.join(errors)}"
        ) from exc


def load_duckdb_extension(connection: Any, name: str) -> None:
    """Load a DuckDB core extension, preferring a pip-installed wheel.

    Tries, in order: ``duckdb-core-ext-{name}`` wheel path, ``LOAD {name}``
    from configured extension directories, then ``INSTALL`` + ``LOAD`` from
    the DuckDB extension repository.

    :param connection: Open DuckDB connection.
    :param name: Extension name such as ``vss`` or ``fts``.
    :raises ImportError: If the extension cannot be loaded any of those ways.
    """
    errors: list[str] = []
    module_name = f"duckdb_core_ext_{name}"
    try:
        module = __import__(module_name)
        load_path = module.get_extension_load_path()
        escaped = str(load_path).replace("'", "''")
        connection.execute(f"LOAD '{escaped}'")
        return
    except ImportError as exc:
        errors.append(f"{module_name} is not installed: {exc}")
    except Exception as exc:
        errors.append(f"LOAD from {module_name} wheel failed: {exc}")

    try:
        connection.execute(f"LOAD {name}")
        return
    except Exception as exc:
        errors.append(f"LOAD {name} failed: {exc}")

    try:
        connection.execute(f"INSTALL {name}")
        connection.execute(f"LOAD {name}")
    except Exception as exc:
        errors.append(f"INSTALL/LOAD {name} failed: {exc}")
        raise ImportError(
            f"The DuckDB {name} extension is required for DuckDBDocStore. "
            "Install with `pip install llamabot[duckdb]`, which includes the "
            f"duckdb-core-ext-{name} wheel so the extension does not download "
            "at runtime when the wheel matches this DuckDB version. "
            f"Details: {'; '.join(errors)}"
        ) from exc


def connect_duckdb_with_vss_fts(db_path: Path) -> Any:
    """Open a persisted DuckDB file with VSS and FTS loaded.

    Connects to an in-memory database first, loads the extensions, enables
    experimental HNSW persistence, then ATTACHes the file. Loading VSS before
    ATTACH is required so WAL recovery can replay an HNSW index.

    :param db_path: Path to the ``.duckdb`` file.
    :return: Connection whose current database is the attached file.
    :raises ImportError: If duckdb or the VSS/FTS extensions cannot be loaded.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "duckdb is required for DuckDBDocStore. "
            "Please `pip install llamabot[duckdb]` to use the DuckDB document store."
        ) from exc

    config: dict[str, Any] = {}
    try:
        import duckdb_core_ext_vss

        config["extension_directories"] = [duckdb_core_ext_vss.get_extensions_dir()]
    except ImportError:
        pass

    if config:
        connection = duckdb.connect(":memory:", config=config)
    else:
        connection = duckdb.connect(":memory:")

    load_duckdb_extension(connection, "vss")
    load_duckdb_extension(connection, "fts")
    connection.execute("SET hnsw_enable_experimental_persistence = true")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    path_sql = Path(db_path).resolve().as_posix().replace("'", "''")
    connection.execute(f"ATTACH '{path_sql}' AS docstore")
    connection.execute("USE docstore")
    return connection


class SQLiteVecDocStore(AbstractDocumentStore):
    """A document store backed by SQLite with sqlite-vec and FTS5.

    Documents live in a regular table. Keyword search uses SQLite FTS5 (BM25).
    Vector search uses sqlite-vec ``vec0``. retrieve() fuses the two ranked
    lists with reciprocal rank fusion. The store persists to a single ``.db``
    file under ``storage_path``.

    :param table_name: Name used for the database file. Slugified like LanceDB.
    :param storage_path: Directory that holds the ``.db`` file.
    :param embedding_model: Sentence-transformers model name for embeddings.
    :raises ImportError: If sqlite-vec, sentence-transformers, or a SQLite
        connection that can load extensions is unavailable.
    """

    def __init__(
        self,
        table_name: str,
        storage_path: Path = Path.home() / ".llamabot" / "sqlite_vec",
        embedding_model: str = "minishlab/potion-base-8M",
    ):
        try:
            import sqlite_vec  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "sqlite-vec is required for SQLiteVecDocStore. "
                "Please `pip install llamabot[sqlite-vec]` to use the SQLite "
                "vector document store."
            ) from exc

        try:
            self.embedder = shared_sentence_transformer(embedding_model)
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SQLiteVecDocStore. "
                "Please `pip install llamabot[sqlite-vec]` to use the SQLite "
                "vector document store."
            ) from exc

        self.embedding_model_name = embedding_model
        self.dim = int(self.embedder.get_sentence_embedding_dimension())

        table_name = slugify.slugify(table_name, separator="-")
        self.table_name = table_name
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_path / f"{table_name}.db"
        self.db = connect_sqlite_with_vec(self.db_path)
        from sqlite_vec import serialize_float32

        self.serialize_float32 = serialize_float32
        self.create_schema()
        self.existing_records = [
            row[0]
            for row in self.db.execute("SELECT document FROM documents").fetchall()
        ]

    def create_schema(self) -> None:
        """Create the documents, FTS5, and vec0 tables if they do not exist."""
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                document TEXT NOT NULL
            )
            """
        )
        self.db.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
            USING fts5(document, content='documents', content_rowid='id')
            """
        )
        self.db.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_vec
            USING vec0(embedding float[{self.dim}])
            """
        )
        self.db.execute(
            """
            CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                INSERT INTO documents_fts(rowid, document)
                VALUES (new.id, new.document);
            END
            """
        )
        self.db.execute(
            """
            CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                INSERT INTO documents_fts(documents_fts, rowid, document)
                VALUES ('delete', old.id, old.document);
            END
            """
        )
        self.db.commit()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the configured sentence-transformer.

        :param texts: Documents or queries to embed.
        :return: One float vector per input text.
        """
        encoded = self.embedder.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], (int, float)):
            return [embedding_values(encoded)]
        return [embedding_values(row) for row in encoded]

    def __contains__(self, other: str) -> bool:
        """Check whether a document is in the store.

        :param other: The document to search for.
        :return: True if the document is in the store.
        """
        return other in self.existing_records

    def append(self, document: str) -> None:
        """Append a document to the store.

        :param document: The document to append.
        """
        self.extend([document])

    def extend(self, documents: list[str]) -> None:
        """Extend the store with a list of documents.

        :param documents: The documents to append.
        """
        new_docs = new_unique_documents(documents, self.existing_records)
        if not new_docs:
            return
        vectors = self.embed_texts(new_docs)
        cursor = self.db.cursor()
        for document, vector in zip(new_docs, vectors):
            cursor.execute("INSERT INTO documents (document) VALUES (?)", (document,))
            doc_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO documents_vec (rowid, embedding) VALUES (?, ?)",
                (doc_id, self.serialize_float32(vector)),
            )
            self.existing_records.append(document)
        self.db.commit()

    def vector_ranked_ids(self, query: str, n_results: int) -> list[int]:
        """Return document ids ranked by sqlite-vec distance.

        :param query: Query text.
        :param n_results: Maximum number of ids to return.
        :return: Document ids, nearest first.
        """
        packed = self.serialize_float32(self.embed_texts([query])[0])
        rows = self.db.execute(
            """
            SELECT rowid
            FROM documents_vec
            WHERE embedding MATCH ?
            ORDER BY distance
            LIMIT ?
            """,
            (packed, n_results),
        ).fetchall()
        return [row[0] for row in rows]

    def keyword_ranked_ids(self, query: str, n_results: int) -> list[int]:
        """Return document ids ranked by FTS5 BM25.

        :param query: Query text.
        :param n_results: Maximum number of ids to return.
        :return: Document ids, best BM25 first.
        """
        match = fts5_match_query(query)
        if match is None:
            return []
        try:
            rows = self.db.execute(
                """
                SELECT rowid
                FROM documents_fts
                WHERE documents_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match, n_results),
            ).fetchall()
        except Exception:
            return []
        return [row[0] for row in rows]

    def documents_for_ids(self, ids: list[int]) -> list[str]:
        """Load document text for ids, preserving the given order.

        :param ids: Document ids.
        :return: Document strings for ids that still exist.
        """
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT id, document FROM documents WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        by_id = {row[0]: row[1] for row in rows}
        return [by_id[doc_id] for doc_id in ids if doc_id in by_id]

    def retrieve(self, query: str, n_results: int = 10) -> list[str]:
        """Retrieve documents with hybrid BM25 + vector search fused by RRF.

        :param query: The query to use to retrieve documents.
        :param n_results: The number of results to retrieve.
        :return: A list of documents ranked by fused relevance.
        """
        if not self.existing_records:
            return []
        candidate_n = max(n_results, 10)
        vector_ids = self.vector_ranked_ids(query, candidate_n)
        keyword_ids = self.keyword_ranked_ids(query, candidate_n)
        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
        if not fused:
            fused = vector_ids or keyword_ids
        return self.documents_for_ids(fused[:n_results])

    def reset(self) -> None:
        """Reset the document store, clearing all data."""
        self.db.execute("DROP TRIGGER IF EXISTS documents_ai")
        self.db.execute("DROP TRIGGER IF EXISTS documents_ad")
        self.db.execute("DROP TABLE IF EXISTS documents_fts")
        self.db.execute("DROP TABLE IF EXISTS documents_vec")
        self.db.execute("DROP TABLE IF EXISTS documents")
        self.db.commit()
        self.create_schema()
        self.existing_records = []

    def close(self) -> None:
        """Close the SQLite connection."""
        if self.db is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> "SQLiteVecDocStore":
        """Return the store for use as a context manager.

        :return: This store.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        """Close the store when leaving a ``with`` block.

        :param exc_type: Exception type, if an error was raised.
        :param exc: Exception instance, if an error was raised.
        :param tb: Traceback, if an error was raised.
        """
        self.close()


class DuckDBDocStore(AbstractDocumentStore):
    """A document store backed by DuckDB with VSS (HNSW) and FTS.

    Documents, embeddings, BM25 (FTS extension), and an HNSW index live in a
    single ``.duckdb`` file. retrieve() fuses BM25 and vector rankings with
    reciprocal rank fusion. HNSW persistence uses DuckDB's experimental flag
    ``hnsw_enable_experimental_persistence``.

    DuckDB's VSS docs warn that WAL recovery for HNSW custom indexes is not
    fully implemented: an unclean shutdown with uncommitted changes can
    corrupt the index or lose data. This store checkpoints after writes and
    on close() so a normal exit flushes the WAL. Prefer ``with DuckDBDocStore(...)``
    or an explicit ``close()`` after writes.

    :param table_name: Name used for the database file. Slugified like LanceDB.
    :param storage_path: Directory that holds the ``.duckdb`` file.
    :param embedding_model: Sentence-transformers model name for embeddings.
    :raises ImportError: If duckdb, sentence-transformers, or the VSS/FTS
        extensions are unavailable.
    """

    def __init__(
        self,
        table_name: str,
        storage_path: Path = Path.home() / ".llamabot" / "duckdb",
        embedding_model: str = "minishlab/potion-base-8M",
    ):
        try:
            import duckdb  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "duckdb is required for DuckDBDocStore. "
                "Please `pip install llamabot[duckdb]` to use the DuckDB document store."
            ) from exc

        try:
            self.embedder = shared_sentence_transformer(embedding_model)
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for DuckDBDocStore. "
                "Please `pip install llamabot[duckdb]` to use the DuckDB "
                "document store."
            ) from exc

        self.embedding_model_name = embedding_model
        self.dim = int(self.embedder.get_sentence_embedding_dimension())
        self.fts_incremental = False

        table_name = slugify.slugify(table_name, separator="-")
        self.table_name = table_name
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_path / f"{table_name}.duckdb"
        self.connection = connect_duckdb_with_vss_fts(self.db_path)
        self.create_schema()
        rows = self.connection.execute("SELECT document FROM documents").fetchall()
        self.existing_records = [row[0] for row in rows]
        max_id = self.connection.execute(
            "SELECT COALESCE(MAX(id), 0) FROM documents"
        ).fetchone()[0]
        self.next_id = int(max_id) + 1

    def create_schema(self) -> None:
        """Create the documents table and search indexes if they do not exist."""
        self.connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                document VARCHAR NOT NULL,
                embedding FLOAT[{self.dim}]
            )
            """
        )
        self.ensure_hnsw_index()
        self.ensure_fts_index()

    def ensure_hnsw_index(self) -> None:
        """Create the HNSW index when VSS allows it."""
        try:
            self.connection.execute(
                "CREATE INDEX IF NOT EXISTS documents_hnsw "
                "ON documents USING HNSW (embedding)"
            )
        except Exception:
            pass

    def fts_schema_exists(self) -> bool:
        """Return whether the FTS schema for the documents table exists.

        :return: True if ``fts_main_documents`` is present.
        """
        try:
            rows = self.connection.execute(
                "SELECT schema_name FROM duckdb_schemas() "
                "WHERE schema_name = 'fts_main_documents'"
            ).fetchall()
        except Exception:
            return False
        return bool(rows)

    def fts_index_is_incremental(self) -> bool:
        """Return whether INSERT/DELETE triggers keep the FTS index in sync.

        DuckDB 2.x ``create_fts_index(..., incremental=1)`` installs ``__fts_...``
        triggers on the documents table. A static index (incremental create
        failed, or an older file without triggers) has an ``fts_main_documents``
        schema but no such triggers. Presence of the schema alone is not enough.

        :return: True when FTS incremental triggers exist on ``documents``.
        """
        try:
            rows = self.connection.execute(
                """
                SELECT trigger_name
                FROM duckdb_triggers()
                WHERE table_name = 'documents'
                  AND event_manipulation = 'INSERT'
                """
            ).fetchall()
        except Exception:
            return False
        return any("fts" in str(row[0]).lower() for row in rows)

    def create_incremental_fts_index(self) -> bool:
        """Try to create an FTS index maintained by INSERT/DELETE triggers.

        :return: True if the incremental PRAGMA succeeded.
        """
        try:
            self.connection.execute(
                "PRAGMA create_fts_index("
                "'documents', 'id', 'document', overwrite=1, incremental=1)"
            )
            return True
        except Exception:
            return False

    def create_static_fts_index(self) -> None:
        """Create or rebuild a non-incremental FTS index over current rows."""
        try:
            self.connection.execute(
                "PRAGMA create_fts_index(" "'documents', 'id', 'document', overwrite=1)"
            )
        except Exception:
            pass

    def ensure_fts_index(self) -> None:
        """Create the FTS index, preferring incremental maintenance when present.

        An existing ``fts_main_documents`` schema is treated as incremental only
        when INSERT triggers actually exist. Otherwise later writes rebuild the
        static index so BM25 stays current across close/reopen.
        """
        if self.fts_index_is_incremental():
            self.fts_incremental = True
            return
        if not self.fts_schema_exists():
            if self.create_incremental_fts_index() and self.fts_index_is_incremental():
                self.fts_incremental = True
                return
            self.create_static_fts_index()
        self.fts_incremental = False

    def refresh_fts_index(self) -> None:
        """Rebuild the FTS index when incremental maintenance is unavailable."""
        if self.fts_incremental:
            return
        self.create_static_fts_index()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the configured sentence-transformer.

        :param texts: Documents or queries to embed.
        :return: One float vector per input text.
        """
        encoded = self.embedder.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], (int, float)):
            return [embedding_values(encoded)]
        return [embedding_values(row) for row in encoded]

    def __contains__(self, other: str) -> bool:
        """Check whether a document is in the store.

        :param other: The document to search for.
        :return: True if the document is in the store.
        """
        return other in self.existing_records

    def append(self, document: str) -> None:
        """Append a document to the store.

        :param document: The document to append.
        """
        self.extend([document])

    def extend(self, documents: list[str]) -> None:
        """Extend the store with a list of documents.

        :param documents: The documents to append.
        """
        new_docs = new_unique_documents(documents, self.existing_records)
        if not new_docs:
            return
        vectors = self.embed_texts(new_docs)
        for document, vector in zip(new_docs, vectors):
            vec_sql = float_array_sql(vector)
            self.connection.execute(
                f"""
                INSERT INTO documents (id, document, embedding)
                VALUES (?, ?, {vec_sql}::FLOAT[{self.dim}])
                """,
                [self.next_id, document],
            )
            self.next_id += 1
            self.existing_records.append(document)
        self.ensure_hnsw_index()
        self.refresh_fts_index()
        self.checkpoint()

    def vector_ranked_ids(self, query: str, n_results: int) -> list[int]:
        """Return document ids ranked by embedding distance.

        :param query: Query text.
        :param n_results: Maximum number of ids to return.
        :return: Document ids, nearest first.
        """
        vector = self.embed_texts([query])[0]
        vec_sql = float_array_sql(vector)
        rows = self.connection.execute(
            f"""
            SELECT id
            FROM documents
            ORDER BY array_distance(embedding, {vec_sql}::FLOAT[{self.dim}])
            LIMIT {int(n_results)}
            """
        ).fetchall()
        return [int(row[0]) for row in rows]

    def keyword_ranked_ids(self, query: str, n_results: int) -> list[int]:
        """Return document ids ranked by DuckDB FTS BM25.

        :param query: Query text.
        :param n_results: Maximum number of ids to return.
        :return: Document ids, best BM25 first.
        """
        if not self.fts_schema_exists():
            return []
        candidates = [query]
        tokens = alphanumeric_tokens(query)
        stripped = " ".join(tokens)
        if stripped and stripped != query:
            candidates.append(stripped)
        for candidate in candidates:
            ids = self.match_bm25_ids(candidate, n_results)
            if ids:
                return ids
        return []

    def match_bm25_ids(self, query: str, n_results: int) -> list[int]:
        """Run DuckDB FTS match_bm25 and return ranked document ids.

        ``match_bm25`` is treated as having side effects, so DuckDB 2.x rejects
        ``WHERE score IS NOT NULL`` on the alias. The subquery form filters
        after the score is computed.

        :param query: Query text passed to ``match_bm25``.
        :param n_results: Maximum number of ids to return.
        :return: Document ids, best BM25 first, or empty if the query fails.
        """
        statements = [
            """
            SELECT id, score FROM (
                SELECT id, fts_main_documents.match_bm25(id, $1) AS score
                FROM documents
            ) ranked
            WHERE score IS NOT NULL
            ORDER BY score DESC
            LIMIT $2
            """,
            """
            SELECT id, score FROM (
                SELECT id, fts_main_documents.match_bm25(id, ?) AS score
                FROM documents
            ) ranked
            WHERE score IS NOT NULL
            ORDER BY score DESC
            LIMIT ?
            """,
        ]
        for sql in statements:
            try:
                rows = self.connection.execute(sql, [query, n_results]).fetchall()
            except Exception:
                continue
            return [int(row[0]) for row in rows]
        return []

    def documents_for_ids(self, ids: list[int]) -> list[str]:
        """Load document text for ids, preserving the given order.

        :param ids: Document ids.
        :return: Document strings for ids that still exist.
        """
        if not ids:
            return []
        placeholders = ",".join(str(int(doc_id)) for doc_id in ids)
        rows = self.connection.execute(
            f"SELECT id, document FROM documents WHERE id IN ({placeholders})"
        ).fetchall()
        by_id = {int(row[0]): row[1] for row in rows}
        return [by_id[doc_id] for doc_id in ids if doc_id in by_id]

    def retrieve(self, query: str, n_results: int = 10) -> list[str]:
        """Retrieve documents with hybrid BM25 + vector search fused by RRF.

        :param query: The query to use to retrieve documents.
        :param n_results: The number of results to retrieve.
        :return: A list of documents ranked by fused relevance.
        """
        if not self.existing_records:
            return []
        candidate_n = max(n_results, 10)
        vector_ids = self.vector_ranked_ids(query, candidate_n)
        keyword_ids = self.keyword_ranked_ids(query, candidate_n)
        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
        if not fused:
            fused = vector_ids or keyword_ids
        return self.documents_for_ids(fused[:n_results])

    def reset(self) -> None:
        """Reset the document store, clearing all data."""
        try:
            self.connection.execute("PRAGMA drop_fts_index('documents')")
        except Exception:
            pass
        self.connection.execute("DROP INDEX IF EXISTS documents_hnsw")
        self.connection.execute("DROP TABLE IF EXISTS documents")
        self.fts_incremental = False
        self.create_schema()
        self.existing_records = []
        self.next_id = 1
        self.checkpoint()

    def checkpoint(self) -> None:
        """Flush the WAL into the database file.

        DuckDB serializes the HNSW index on checkpoint. Doing that after writes
        and on close shrinks the window of uncommitted index changes if the
        process stops uncleanly. WAL recovery for HNSW remains experimental.
        """
        if self.connection is None:
            return
        try:
            self.connection.execute("CHECKPOINT")
        except Exception:
            pass

    def close(self) -> None:
        """Checkpoint and close the DuckDB connection."""
        if self.connection is not None:
            self.checkpoint()
            self.connection.close()
            self.connection = None

    def __enter__(self) -> "DuckDBDocStore":
        """Return the store for use as a context manager.

        :return: This store.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        """Checkpoint and close the store when leaving a ``with`` block.

        :param exc_type: Exception type, if an error was raised.
        :param exc: Exception instance, if an error was raised.
        :param tb: Traceback, if an error was raised.
        """
        self.close()
