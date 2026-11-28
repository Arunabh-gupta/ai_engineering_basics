# Chapter 8 — Retrieval-Augmented Generation (RAG)

Build a document-question-answering service using the Chapter 7 vector search system.

## Tasks

### Step 1 — Define the RAG request and response

Create Pydantic models for:

- user question
- optional `top_k` and similarity threshold
- retrieved source references
- final answer

### Step 2 — Create a retrieval service

Call the existing semantic search function and return the most relevant chunks for a question.

### Step 3 — Build a context formatter

Convert retrieved chunks into a clearly delimited prompt context. Preserve source and chunk identifiers.

### Step 4 — Create a grounded prompt

Write a prompt that instructs the model to answer only from the supplied context. Define what it should say when the context is insufficient.

### Step 5 — Add an LLM answer client

Reuse the Chapter 5 client pattern to send the question and formatted context to the chat model.

### Step 6 — Implement the RAG service

Connect the complete flow:

```text
question
  → retrieve chunks
  → build context
  → call LLM
  → return answer and sources
```

### Step 7 — Add citations or source references

Return enough information for the caller to identify which chunks supported the answer.

### Step 8 — Handle no-context cases

Return a clear response when no chunks pass the threshold. Do not call the LLM with an empty context.

### Step 9 — Add API endpoints

Create an endpoint such as `POST /ask` and validate malformed questions, invalid search parameters, and missing indexed documents.

### Step 10 — Add tests

Test:

- retrieval is called with the correct parameters
- context formatting
- grounded prompt construction
- LLM success and failure
- no relevant context
- source references
- API validation

Mock both the embedding client and LLM client. Tests must not make real provider calls.

### Step 11 — Add a small evaluation dataset

Create question-and-answer examples with expected source chunks. Measure retrieval quality separately from answer quality.

### Step 12 — Run and review

Run the service with Docker Compose, test `/ask`, inspect the returned sources, write interview answers, and request a final review and rating.

