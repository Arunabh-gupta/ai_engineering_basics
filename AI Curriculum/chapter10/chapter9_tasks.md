# Chapter 9 — Better RAG

Improve the Chapter 8 RAG pipeline without spending most of the chapter building a large manually labeled evaluation dataset.

The focus is practical retrieval improvement. Formal RAG evaluation metrics and frameworks will be studied through articles and examples rather than implemented fully here.

## Tasks

### Step 1 — Establish a small smoke-test set

Create only 5–10 representative questions:

- questions answered by the document
- one question requiring multiple chunks
- one question with no answer in the document
- one ambiguous question

Use document-level expectations where possible. Do not manually label every chunk.

### Step 2 — Compare chunking strategies

Compare two or three strategies, such as fixed-size chunks, sentence-aware chunks, and different overlap values. Use the smoke-test questions to inspect retrieval and answer quality manually.

### Step 3 — Add neighboring-chunk retrieval

When a chunk is selected, optionally include adjacent chunks to preserve information that crosses a chunk boundary.

### Step 4 — Add metadata filtering

Support filters such as document ID, source, category, chapter, or date. Verify that filtering happens before final ranking.

### Step 5 — Add context selection

Remove duplicate or highly overlapping chunks, preserve useful ordering, and enforce a context-size budget before calling the LLM.

### Step 6 — Add query rewriting

Create a simple query transformation step for vague or conversation-dependent questions. Compare retrieval using the original and rewritten queries.

### Step 7 — Implement a simple reranking experiment

Retrieve a larger candidate set, then rerank candidates using a simple heuristic or reranker model. Compare the final context with the baseline.

### Step 8 — Improve citation validation

Require source IDs in the structured answer and verify that every returned citation belongs to the retrieved source set.

### Step 9 — Test failure modes

Test no relevant context, oversized context, duplicate chunks, conflicting chunks, invalid citations, vague queries, and embedding or Redis failures.

### Step 10 — Read about formal RAG evaluation

Study precision@k, recall@k, MRR, nDCG, faithfulness, answer relevancy, context precision, and context recall. Review how tools such as Ragas and DeepEval use evaluation datasets.

Do not build a large evaluation framework for this chapter.

### Step 11 — Compare the baseline and improved pipeline

Using the small smoke-test set, compare retrieved-context relevance, answer groundedness, citation correctness, latency, and prompt size. Record qualitative observations rather than claiming statistically significant benchmark results.

### Step 12 — Final review

Run the improved service in Docker, write interview answers, create Chapter 9 notes, and request a final review and rating.

