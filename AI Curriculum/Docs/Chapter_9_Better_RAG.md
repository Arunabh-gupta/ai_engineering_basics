# Chapter 9 — Better RAG

## Scope

Chapter 9 focuses on understanding how to improve retrieval quality. The implementation remains intentionally small: use a smoke-test set, make one query-rewriting module, and study the remaining production optimizations rather than building a complete evaluation platform.

## Implemented concepts

### Query rewriting

Query rewriting transforms a user question into retrieval-friendly variants while preserving its meaning. Useful variants include:

- standalone rewrites for conversational questions
- clarification of ambiguous questions
- synonym expansion
- multiple search queries for the same intent
- decomposition of complex questions into smaller questions

The Chapter 9 rewriter uses the existing LLM client and returns structured query variants. The original query is retained so that rewriting cannot completely remove the user’s original intent.

### Smoke-test evaluation

The evaluation dataset contains a small set of representative questions:

- direct fact questions
- conceptual questions
- multi-chunk questions
- neighboring-context questions
- paraphrased questions
- ambiguous questions
- unanswerable questions
- comparison questions
- long-context questions

This is useful for qualitative comparison, but it is not a statistically rigorous benchmark.

### Retrieval metrics

When expected source labels are available:

```text
precision@k = relevant retrieved chunks / retrieved chunks
recall@k = relevant retrieved chunks / expected relevant chunks
```

Questions without expected source labels are marked `not_labeled` instead of receiving misleading metric values.

## Topics to read

- Fixed-size, sentence, paragraph, semantic, and recursive chunking
- Chunk overlap and chunk-boundary problems
- Query rewriting and query expansion
- Multi-query retrieval
- Query decomposition
- HyDE (Hypothetical Document Embeddings)
- Metadata filtering
- Neighboring-chunk retrieval
- Context deduplication and compression
- Context-window management
- Reranking and cross-encoders
- Hybrid search using keyword and vector retrieval
- Dense versus sparse retrieval
- Precision@k and recall@k
- MRR and nDCG
- Faithfulness and answer relevancy
- Context precision and context recall
- Citation validation
- Hallucination detection
- RAG failure modes
- Ragas and DeepEval
- Latency, cost, and token optimization
- Vector indexes and approximate nearest-neighbor search

## Interview preparation

Be prepared to explain:

- why retrieval can fail
- why relevant chunks can still produce a poor answer
- how reranking improves retrieval
- retrieval evaluation versus generation evaluation
- how to reduce hallucinations
- how to choose `top_k`
- how to handle long documents
- how hybrid search works
- how to evaluate RAG without perfect labels
- how to debug a low-quality RAG answer

