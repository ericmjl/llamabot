# Graph store — Low-Level Design

**Created**: 2026-12-01

**Last updated**: 2026-12-01

**HLD Link**: [../../high-level-design.md](../../high-level-design.md)

## Requirements (EARS)

- [graphstore-EARS.md](./graphstore-EARS.md) — models, store interface, Ladybug and NetworkX backends, extractor, packaging.

## Overview

LlamaBot already has document stores (`LanceDBDocStore` and friends) for RAG. Knowledge graphs need a parallel convenience layer: extract entities and relations from text, persist them in an embedded graph database, retrieve a neighborhood around a query, and feed that neighborhood to a bot.

This feature adds `llamabot.components.graphstore` with:

- Pydantic models `Entity`, `Relation`, `ExtractedGraph`, and `RetrievedSubgraph`
- `AbstractGraphStore` with `append`, `extend`, `retrieve`, `reset`, and `query`
- `LadybugGraphStore` — on-disk LadybugDB (MIT, embedded Cypher, community continuation of archived Kuzu)
- `NetworkXGraphStore` — in-memory implementation used as a lightweight backend and test double
- `extract_graph` / `KnowledgeGraphBot` — thin `StructuredBot` wrapper with `ExtractedGraph` as `pydantic_model`

It does not wrap GraphRAG, LlamaIndex, or Graphiti.

## Modules

| Module | Role |
| ------ | ---- |
| `llamabot.components.graphstore.models` | Pydantic graph types and LLM-ready text formatting |
| `llamabot.components.graphstore.store` | `AbstractGraphStore`, embedding helpers, seed ranking |
| `llamabot.components.graphstore.ladybug` | `LadybugGraphStore` |
| `llamabot.components.graphstore.networkx_store` | `NetworkXGraphStore` |
| `llamabot.components.graphstore.extract` | `extract_graph`, `KnowledgeGraphBot` |

Public names are re-exported from `llamabot.components.graphstore`.

## Data models

### Entity

| Field | Type | Description |
| ----- | ---- | ----------- |
| name | str | Canonical entity name |
| label | str | Type or class (Person, Org, …) |
| properties | dict[str, Any] | Optional extra attributes |

Identity in the store is `label:name`.

### Relation

| Field | Type | Description |
| ----- | ---- | ----------- |
| source | str | Name of the source entity |
| relation | str | Relationship type |
| target | str | Name of the target entity |
| properties | dict[str, Any] | Optional extra attributes |

### ExtractedGraph

| Field | Type | Description |
| ----- | ---- | ----------- |
| entities | list[Entity] | Nodes to upsert |
| relations | list[Relation] | Edges to upsert |

`append` / `extend` accept `ExtractedGraph` objects. Relation endpoints that are missing from `entities` are created as stubs with label `Entity`.

### RetrievedSubgraph

| Field | Type | Description |
| ----- | ---- | ----------- |
| entities | list[Entity] | Nodes in the neighborhood |
| relations | list[Relation] | Edges among those nodes |
| text | str | LLM-ready serialization (computed) |

`retrieve` returns `RetrievedSubgraph`. `n_results` is the number of **seed** nodes, not the size of the expanded subgraph.

## LadybugGraphStore

Constructor mirrors `LanceDBDocStore` convenience:

- `graph_name: str` (slugified with underscores for Cypher identifiers)
- `storage_path` defaults to `~/.llamabot/ladybug`
- Database file is `storage_path / "graphs.lbdb"` (Ladybug rejects a directory path)
- `embedding_model` defaults to `minishlab/potion-base-8M`
- `embedder` is an optional `Callable[[str], list[float]]` so tests can inject a fake

Ladybug is imported inside `__init__`. Missing install raises `ImportError` telling the user to `pip install llamabot[graph]`.

### Schema

Verified against Ladybug 0.23.1:

- `CREATE GRAPH {name} ANY` then `USE GRAPH {name}` (not `USE {name}`; that looks up a database)
- Open-type nodes store properties as JSON on `_nodes` and cannot host a `FLOAT[n]` vector index
- Therefore the store also declares a typed `Entity` node table and `Relation` rel table **inside** the ANY graph, with extracted types in `Entity.label`

```cypher
CREATE GRAPH {name} ANY;
USE GRAPH {name};
CREATE NODE TABLE IF NOT EXISTS Entity(
  id STRING PRIMARY KEY,
  name STRING,
  label STRING,
  properties STRING,
  text STRING,
  embedding FLOAT[{dim}]
);
CREATE REL TABLE IF NOT EXISTS Relation(
  FROM Entity TO Entity,
  relation STRING,
  properties STRING
);
```

`dim` is `len(embedder("dimension-probe"))`. Vector (`INSTALL VECTOR; LOAD VECTOR`) and FTS (`INSTALL FTS; LOAD FTS`) indexes are created on `Entity.embedding` and `Entity.text`/`name`/`label` when those extensions load. If extension install fails, retrieve ranks embeddings in Python and matches query tokens against `text`.

`query(cypher, params=None)` is a Cypher escape hatch on the current graph.

`reset` drops the named graph and recreates the schema. `close` closes the Ladybug connection and database so a later process can reopen the same file.

## NetworkXGraphStore

Same interface, in memory, `networkx.MultiDiGraph`. `query` raises `NotImplementedError` because there is no Cypher engine. Used when Ladybug is unavailable (including Python 3.10, where current Ladybug wheels require 3.11+) and as a test double.

## Retrieve

1. Embed the query with the store embedder.
2. Rank entity nodes by cosine similarity; combine with full-text (Ladybug `QUERY_FTS_INDEX` or token overlap).
3. Take up to `n_results` seeds.
4. Expand `hops` neighbors (undirected).
5. Return `RetrievedSubgraph` for that node set.

## Extractor

`KnowledgeGraphBot` constructs a `StructuredBot` with `pydantic_model=ExtractedGraph` and `stream_target="none"`. `extract_graph(text, model_name=...)` instantiates that bot and returns `ExtractedGraph`. Tests inject a mock bot via the `bot` argument.

The older `llamabot.bot.kgbot.KGBot` is unchanged (JSON triplets, not this store).

## Packaging

Optional extra `llamabot[graph]`:

- `ladybug>=0.23` with environment marker `python_version >= "3.11"`
- `networkx`
- `sentence-transformers` (same default model as `LanceDBDocStore`)

LlamaBot’s floor stays `>=3.10`. Ladybug 0.23 dropped 3.10; 0.16.x still allowed 3.10 but the APIs this store uses (`USE GRAPH`, vector/FTS extensions) are documented for current Ladybug. Python 3.10 users get `NetworkXGraphStore` from the same extra. CI unit tests run on 3.12/3.13.

Ladybug, networkx, and sentence-transformers are imported lazily so `pip install .` (no extras) and the import-time benchmark do not load them.

## Traceability

| EARS ID | Code |
| ------- | ---- |
| `GRAPH-MODEL-*` | `llamabot/components/graphstore/models.py` |
| `GRAPH-STORE-*` | `llamabot/components/graphstore/store.py` |
| `GRAPH-LB-*` | `llamabot/components/graphstore/ladybug.py` |
| `GRAPH-NX-*` | `llamabot/components/graphstore/networkx_store.py` |
| `GRAPH-EXT-*` | `llamabot/components/graphstore/extract.py` |
| `GRAPH-PKG-*` | `pyproject.toml` |

## Related Documents

- [High-Level Design](../../high-level-design.md)
- [Graph store EARS](./graphstore-EARS.md)
- [StructuredBot LLD](../structuredbot/LLD.md) — extractor uses `StructuredBot`
- [QueryBot LLD](../querybot/LLD.md) — document-store analogue, not a dependency
