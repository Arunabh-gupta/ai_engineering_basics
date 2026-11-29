# Chapter 9 — Better RAG

Improve the Chapter 8 RAG system by measuring and improving retrieval quality.

## Tasks

### Step 1 — Create a retrieval evaluation dataset

Create questions with expected relevant document and chunk IDs. Include easy, ambiguous, and multi-part questions.

### Step 2 — Compare chunking strategies

Compare fixed-size chunking, sentence-aware chunking, paragraph chunking, and different overlap values.

### Step 3 — Measure retrieval quality

Implement simple `precision@k`, `recall@k`, and mean similarity metrics using the evaluation dataset.

### Step 4 — Add query rewriting

Create a query transformation step that expands vague questions or converts conversation-dependent questions into standalone search queries.

### Step 5 — Add metadata filtering

Allow filters such as document ID, source, category, chapter, or date to reduce the retrieval search space.

### Step 6 — Add context selection

Remove duplicate, overlapping, or low-value chunks before constructing the final prompt. Enforce a context budget.

### Step 7 — Implement neighboring-chunk retrieval

When a chunk is selected, optionally include adjacent chunks to preserve context that crossed a chunk boundary.

### Step 8 — Implement a simple reranker

Retrieve a larger candidate set, then rerank candidates before sending only the best chunks to the LLM.

### Step 9 — Improve citations

Require source IDs in the structured answer and validate that every citation belongs to the retrieved source set.

### Step 10 — Test RAG failure modes

Test vague queries, no-answer queries, duplicate chunks, conflicting documents, oversized context, invalid citations, and retrieval failures.

### Step 11 — Compare versions

Compare the Chapter 8 baseline with the improved system using the same evaluation dataset. Record retrieval metrics, answer quality, latency, and token usage.

### Step 12 — Review

Run the improved service in Docker, write interview answers, and request a final review and rating.

