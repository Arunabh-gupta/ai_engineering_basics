# Chapter 6 - Embeddings

## Goal

Convert text into vectors and use those vectors for semantic search.

Current progress covers embedding generation, basic in-memory storage, Docker execution, and unit testing. Retrieval and similarity will be added later.

## What Is an Embedding?

An embedding is a numerical representation of text meaning.

```text
"How do I reset my password?"
        ↓
[0.12, -0.44, 0.81, ...]
```

Texts with similar meanings should have vectors that are close together in vector space.

## Vector and Dimension

A vector is an ordered list of numbers.

The dimension is the number of values in the vector:

```text
[0.2, 0.7, -0.1] → dimension 3
```

All documents and queries used together must be embedded with the same model and must have the same dimension.

## Documents

The chapter uses documents with metadata:

```json
{
  "id": "doc_001",
  "title": "Password Reset",
  "text": "Users can reset their password from account settings.",
  "category": "account"
}
```

The text is sent to the embedding model. The ID, title, original text, and category are retained alongside the resulting vector.

## NVIDIA Hosted API

For this chapter, the embedding client uses NVIDIA's hosted, OpenAI-compatible API:

```text
your Python client → NVIDIA hosted embeddings endpoint
```

The Python SDK call is conceptually:

```python
response = client.embeddings.create(
    model=embedding_model,
    input=[text],
    encoding_format="float",
)
```

NVIDIA NIM is a different deployment option:

```text
your Python client → self-hosted NIM server
```

NIM is useful when controlling infrastructure, privacy, latency, and scaling matters. The hosted API is simpler for this learning project.

## Embedding Client

The embedding client is responsible for provider communication:

- create the OpenAI-compatible client
- send one or more text inputs
- select the embedding model
- pass provider-specific options such as `input_type` and `truncate`
- return the vector
- expose provider failures to the caller

The client should receive text strings, not complete document dictionaries or raw JSON objects.

Correct:

```python
embedding_client.get_embeddings([document["text"]])
```

Incorrect:

```python
embedding_client.get_embeddings([document])
```

## Configuration

Configuration is read from environment variables rather than hardcoded in source files.

Typical values include:

- API key
- base URL
- embedding model name
- input type
- encoding format
- truncation behavior

API keys must not appear in source code, comments, requirements files, or Docker images. They should be passed at runtime.

## Input Type

Some embedding providers distinguish between:

- `passage`: text being stored for retrieval
- `query`: text used to search stored passages

Use the provider's expected input type consistently. A document and a query may use different input-type values, but they must be compatible with the same embedding model.

## In-Memory Storage

For this stage, storing documents in memory means using Python lists or dictionaries. Redis or a vector database is not required.

Example:

```python
documents_with_embeddings.append({
    "id": document["id"],
    "title": document["title"],
    "text": document["text"],
    "category": document["category"],
    "embedding": embedding,
})
```

The data exists only while the Python process is running. It disappears when the process stops.

Persistent or specialized storage can be introduced later for larger collections, multiple processes, or approximate nearest-neighbor search.

## Document Processing Flow

The current flow is:

```text
load documents.json
        ↓
skip empty text
        ↓
send document text to embedding client
        ↓
validate non-empty list of float values
        ↓
store document metadata with embedding
        ↓
print ID, dimension, and sample vector values
```

The current implementation sends one document at a time. Batch embedding is a later optimization:

```python
embedding_client.get_embeddings(all_texts)
```

When batching, preserve the provider's input order so each vector remains aligned with its document.

## Error Handling

Potential failures include:

- missing configuration
- invalid numeric configuration
- empty document text
- provider timeout
- provider authentication failure
- rate limit
- empty embedding response
- non-numeric embedding values
- inconsistent vector dimensions

The application layer may add document-specific context when re-raising an error:

```python
raise EmbeddingGenerationError(
    f"Failed to generate embedding for {document['id']}"
) from error
```

`raise ... from error` preserves the original low-level cause while adding a useful higher-level message.

## Testing Ordinary Python Code

Pytest can test scripts that are not FastAPI applications.

Keep executable behavior behind:

```python
if __name__ == "__main__":
    main()
```

This prevents API calls from running when the module is imported by tests.

Use a fake embedding client for unit tests:

```python
class FakeEmbeddingClient:
    def get_embeddings(self, input_text):
        return [0.1, 0.2, 0.3]
```

The fake must be instantiated:

```python
FakeEmbeddingClient()
```

Passing `FakeEmbeddingClient` passes the class itself, not an object. Python then treats the supplied input as `self`, causing a missing positional argument error.

Useful tests include:

- successful document storage
- empty text skipping
- embedding type and dimension
- provider failure propagation
- missing configuration
- multiple-document preservation
- consistent vector dimensions
- invalid or empty embedding responses

## Docker

The chapter runs as a Python script rather than a FastAPI server, so the Dockerfile should use:

```dockerfile
CMD ["python", "main.py"]
```

No port needs to be exposed for this command-line workflow. Environment variables can be passed from the shared curriculum `.env` file:

```bash
docker run --rm --env-file ../.env ai-curriculum-chapter6
```

## Remaining Chapter 6 Topics

These notes will be extended as the chapter continues:

- cosine similarity
- vector validation
- in-memory vector store abstraction
- query embeddings
- top-k retrieval
- similarity thresholds
- document chunking and overlap
- semantic-search API
- embedding caching
- retrieval evaluation

## Chapter Takeaway So Far

An embedding is useful only when it stays associated with the original document and metadata:

```text
document text → embedding vector
document ID + metadata + vector → searchable in-memory record
```

## Retrieval and Evaluation Notes

### Cosine Similarity

Cosine similarity compares the direction of two vectors:

```text
small angle → score near 1 → highly similar
90 degrees  → score near 0 → unrelated
large angle → lower score
```

Vectors must have the same dimension. Zero-magnitude vectors must be rejected because the cosine formula would divide by zero.

### Chunking

Chunking divides a long document into smaller searchable pieces. Smaller focused chunks improve retrieval precision and fit model context limits.

Overlap repeats text between neighboring chunks so important context is not lost at boundaries.

Each chunk should retain:

```text
document_id
chunk_id
chunk_index
chunk_text
metadata
embedding
```

### Component Responsibilities

```text
chunking layer     → splits document text
embedding layer    → generates document/query vectors
cache              → avoids repeated expensive work
vector store       → stores vectors and metadata
search layer       → ranks results by similarity
```

These responsibilities should remain separate so each component can be tested and replaced independently.

### Top-k and Threshold

`top_k` is the maximum number of results returned.

A similarity threshold is the minimum score a result must reach. Results below the threshold are removed before applying `top_k`.

```text
score results
    ↓
remove scores below threshold
    ↓
sort descending
    ↓
return top k
```

### Retrieval Evaluation

Evaluation measures search quality, not just code correctness.

Create test queries with known relevant document or chunk IDs.

Precision@k:

```text
relevant results in top-k / total results returned in top-k
```

Recall@k:

```text
relevant results in top-k / total relevant documents
```

`len(relevant_documents)` is only a count, not Precision@k.

Useful evaluation experiments include:

- different chunk sizes
- different overlap values
- different `top_k` values
- different similarity thresholds
- different embedding models
- title included versus title excluded from embedded text

### Scaling

For large collections, replace a Python list with a vector database or indexed vector store. Large-scale retrieval may require:

- approximate nearest-neighbor indexes
- metadata filtering
- embedding caching
- batch processing
- sharding or partitioning
- reranking retrieved results

### Interview Corrections

- An embedding represents the meaning of text, not necessarily one token.
- Documents and queries should use the same compatible embedding model and vector space.
- Different vector dimensions prevent similarity calculation; they do not merely reduce accuracy.
- Cosine similarity is the cosine of the angle between vectors.
- Recall can be simplified as a boolean in a single-answer exercise, but formally it is a ratio.

