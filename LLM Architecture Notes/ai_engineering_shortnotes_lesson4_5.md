# AI Engineering Short Notes

## Lesson 4: Tokens
- Tokens are the smallest units processed by an LLM.
- A token is NOT always a whole word.
- Tokens may be words, subwords, punctuation, numbers or code symbols.
- Pipeline:
  Prompt → Tokenizer → Tokens → Token IDs → Embeddings
- Token IDs are only lookup keys (like database primary keys).
- Token IDs do NOT contain meaning.
- Production concerns based on tokens:
  - Cost
  - Latency
  - Context Window
  - Rate Limits
  - Streaming
- Think in **tokens**, not words.

---

## Lesson 5: Embeddings
- Token IDs cannot represent meaning.
- Embeddings convert tokens into dense vectors.
- Similar meaning → nearby vectors.
- Embeddings are learned during training using gradient descent.
- During inference:
  Token IDs → Embedding Matrix Lookup → Embedding Vectors → Transformer
- The embedding matrix is part of the trained model.
- Analogy: Redis/Database lookup table.
- Used in:
  - Semantic Search
  - RAG
  - Vector Databases
  - Recommendation Systems
  - Similarity Search
  - Memory Retrieval

### Token IDs vs Embeddings

Token IDs
- Lookup key
- No semantic meaning

Embeddings
- Learned vectors
- Encode semantic relationships
- Transformer operates on embeddings, not token IDs.

### Key Takeaways
- IDs identify tokens.
- Embeddings represent meaning.
- Nearby vectors imply semantic similarity.
