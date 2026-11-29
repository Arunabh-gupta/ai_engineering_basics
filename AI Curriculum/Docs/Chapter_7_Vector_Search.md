# Chapter 7 — Vector Search with Redis

## Core ideas

- An embedding is a numerical representation of text. Similar meaning produces vectors that are close in vector space.
- Cosine similarity compares the angle between two vectors. In this project, higher scores indicate greater semantic similarity.
- Query and document embeddings must use the same model and have the same dimensions.
- `top_k` limits the number of returned results; `threshold` removes results below a minimum similarity score.
- Redis strings store serialized records, while Redis sets can maintain an index of unique chunk IDs.
- Redis persistence protects data across restarts, but ordinary Redis storage does not automatically provide nearest-neighbor vector search.
- The current implementation performs brute-force similarity search in Python.

## Chapter 7 architecture

```text
document
  → chunks
  → embeddings
  → Redis records

query
  → query embedding
  → similarity comparison
  → threshold filtering
  → top-k results
```

## Important implementation lessons

- Use deterministic keys for idempotent ingestion. Re-ingesting the same `chunk_id` overwrites the existing record.
- Cache embeddings because generating them is slower and more expensive than reusing them.
- Use a fake Redis client for fast unit tests and Docker Compose for integration testing with a real Redis service.
- Handle Redis failures as `503`, embedding-provider failures as `502`, invalid input as `422`, and an empty index as `404`.
- Approximate nearest-neighbor (ANN) indexes improve search speed for large collections at the cost of a small accuracy tradeoff.

## Current limitations

- Search still scans every stored chunk and calculates cosine similarity in Python.
- Metadata filtering is basic.
- A production system would use a vector index and a clearer ingestion/persistence boundary.

