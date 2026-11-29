# Chapter 8 — Retrieval-Augmented Generation (RAG)

## 1. What RAG solves

A normal LLM answers from its fixed training knowledge. It may not know private, current, or application-specific information. RAG retrieves relevant information from an external knowledge base and supplies it to the LLM as context.

```text
user question
    ↓
query embedding
    ↓
semantic retrieval
    ↓
context construction
    ↓
grounded LLM prompt
    ↓
answer + sources
```

RAG does not retrain the model. It adds relevant information at request time.

## 2. Chapter 8 implementation

The `/ask` endpoint receives a question, `top_k`, and a similarity threshold. The AI service then:

1. Calls semantic search.
2. Checks whether relevant chunks were found.
3. Formats the chunks into delimited context.
4. Builds a grounded prompt.
5. Calls the LLM with an `AskResponse` schema.
6. Returns the generated answer and source references.

## 3. Request and response models

```python
class SourceReference(BaseModel):
    document_id: str
    chunk_id: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
```

Source references provide provenance: they identify which retrieved chunks supported the response.

Example:

```json
{
  "answer": "Elizabeth initially dislikes Darcy because...",
  "sources": [
    {
      "document_id": "pride_prejudice",
      "chunk_id": "pride_prejudice_chunk_12",
      "score": 0.87
    }
  ]
}
```

## 4. Context construction

The context formatter turns search results into clearly separated blocks. Each block can include:

- result number
- document ID
- chunk ID
- similarity score
- chunk text

Delimiters such as `<context>` and `</context>` help distinguish retrieved data from the user’s question and instructions.

The formatter should enforce a size limit. Character limits are a simple first implementation; production systems should estimate or count tokens.

## 5. Grounded prompts

The system prompt instructs the model to:

- answer using only the supplied context
- state clearly when the context is insufficient
- cite sources using valid result numbers

This reduces unsupported claims, but prompt instructions alone cannot guarantee perfect grounding. The application should validate structured output and citations as well.

## 6. No-context behavior

If retrieval returns no results above the threshold, the service should not call the LLM with an empty context. It should return a clear response such as a `404` or a domain-specific “no relevant information found” result.

Avoid spending an LLM request on a predictable no-context case.

## 7. Retrieval quality versus answer quality

- Retrieval quality: whether the correct chunks were selected.
- Context quality: whether the selected chunks are complete, concise, and well ordered.
- Answer quality: whether the LLM produced a correct, grounded, useful answer.

A good answer requires all three stages to work. A strong LLM cannot reliably compensate for missing context.

## 8. Common RAG failure modes

- Poor chunk boundaries split related information.
- Chunks are too large and exceed the useful context budget.
- Chunks are too small and lack necessary context.
- The query and document embeddings use incompatible models or dimensions.
- The similarity threshold is too strict or too loose.
- Retrieved chunks are individually relevant but collectively incomplete.
- Too much irrelevant context adds noise or causes the “lost in the middle” problem.
- The model invents citations or cites an ID that was not retrieved.

## 9. Testing strategy

Mock the embedding and LLM clients. Test retrieval, formatting, prompt construction, no-context behavior, structured responses, source references, and API validation independently. Tests should not make real provider calls.

## 10. Interview questions and answers

### 1. What problem does RAG solve?

RAG supplements an LLM’s fixed training knowledge with relevant external information at request time. It is useful for private, domain-specific, or recently changing data without retraining the model.

### 2. Explain the `/ask` flow.

The endpoint validates the request, retrieves relevant chunks using semantic search, formats them as context, builds a grounded prompt, calls the LLM using a structured response schema, and returns the answer with source references.

### 3. Why retrieve before calling the LLM?

The retrieved chunks provide the information the model should use to answer the question. Without retrieval, the model may not know the private or current information required by the application.

### 4. Why instruct the LLM to use only the context?

This grounds the response in retrieved evidence and reduces hallucinations. It also makes the model’s behavior easier to evaluate and explain.

### 5. Why return source references?

They provide provenance and explainability. Users and developers can inspect which chunks supported the answer, debug retrieval mistakes, and evaluate citation correctness.

### 6. What should happen when no relevant chunks are found?

The system should return a clear no-context response and avoid calling the LLM with empty or irrelevant context. This saves cost and avoids unsupported answers.

### 7. Why is context-length management important?

Excessive context increases cost and latency, may exceed the model’s context window, and can add irrelevant noise. A context budget should select the most useful chunks.

### 8. Retrieval quality versus answer quality?

Retrieval quality measures whether the right chunks were found. Answer quality measures whether the LLM produced a correct and useful response. Good answer quality depends on both retrieval and generation.

### 9. How can invalid citations be prevented?

Provide only valid source IDs to the model, require structured citations, and validate every returned citation against the retrieved source IDs. Invalid citations should be rejected or repaired.

### 10. What if relevant chunks are insufficient together?

Retrieve more candidates, include neighboring chunks, group related chunks, and rerank them. For complex questions, use query rewriting or multi-step retrieval before generating the final answer.

