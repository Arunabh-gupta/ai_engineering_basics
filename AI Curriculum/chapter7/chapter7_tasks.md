## Chapter 7 Remaining Steps

### 1. Duplicate-ID Validation

Implement duplicate handling in Redis.

Decide whether duplicate `chunk_id` should:

- reject the record
- replace the existing record
- update only if content changed

Recommended for now: reject duplicates unless explicitly replacing.

---

### 2. Redis Docker Setup

Add Redis to Docker Compose:

```text
FastAPI container
        ↓
Redis container
```

Configure:

```text
REDIS_URL=redis://redis:6379/0
```

**Docker Compose** runs multiple related containers together.

Test:

```bash
redis-cli ping
```

Expected:

```text
PONG
```

---

### 3. Redis Service Tests

Test:

- add a record
- retrieve a record
- retrieve all records
- count records
- remove one record
- remove all records
- duplicate ID behavior
- missing record behavior

Use a Redis test database or a fake Redis client.

---

### 4. Complete Chunk Ingestion

Create the complete ingestion flow:

```text
uploaded document
    ↓
extract text
    ↓
create chunks
    ↓
generate embeddings
    ↓
create Record objects
    ↓
store records in Redis
```

Make sure chunking itself does not contain unrelated persistence logic.

---

### 5. Metadata Support

Add useful metadata:

```json
{
  "title": "Chapter 1",
  "source": "pride_and_prejudice.txt",
  "category": "literature",
  "chunk_index": 4
}
```

Do not store only `text_length` and `embedding_length`; those are diagnostics rather than useful search metadata.

---

### 6. Search Integration

Connect:

```text
POST /search
    ↓
embed query
    ↓
load records from Redis
    ↓
calculate cosine similarity
    ↓
apply threshold
    ↓
sort by score
    ↓
return top-k results
```

Verify that query and stored embeddings have matching dimensions.

---

### 7. Metadata Filtering

Add optional filters:

```json
{
  "query": "What happens at the ball?",
  "top_k": 3,
  "threshold": 0.5,
  "filters": {
    "category": "chapter"
  }
}
```

**Metadata filtering** restricts the search pool before similarity ranking.

---

### 8. API Error Handling

Return clear HTTP errors for:

- Redis unavailable: `503`
- empty query: `422`
- no records indexed: `404` or `503`
- invalid threshold: `422`
- embedding failure: `502`
- malformed upload: `400`

---

### 9. Testing

Add tests for:

- Redis serialization/deserialization
- duplicate IDs
- chunk ingestion
- search ranking
- threshold filtering
- metadata filtering
- empty Redis store
- dimension mismatch
- API health endpoint
- API search endpoint

Mock the embedding client in unit tests.

---

### 10. Docker Compose

Create:

```text
docker-compose.yml
```

Services:

```text
api
redis
```

Run:

```bash
docker compose up --build
```

Test:

```bash
curl http://localhost:8000/health
```

---

### 11. Performance Comparison

Compare:

```text
in-memory brute-force search
vs
Redis-backed storage
```

Remember: Redis currently provides persistence and shared storage, but it does not automatically provide vector nearest-neighbor indexing. You are still calculating cosine similarity in Python.

---

### 12. Final Chapter Work

Complete:

1. Duplicate-ID validation.
2. Redis tests.
3. Full ingestion flow.
4. Metadata filtering.
5. API error handling.
6. Docker Compose.
7. Search API tests.
8. Chapter 7 notes.
9. Interview answers.
10. Final review and score.