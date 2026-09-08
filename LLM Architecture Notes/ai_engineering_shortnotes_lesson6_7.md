# AI Engineering Short Notes

## Lesson 6: Attention

### Why Attention?
- Embeddings from the embedding matrix capture a token's **general meaning**.
- The transformer must decide **which other tokens should influence each token**.
- Attention is **dynamic** and depends on the current sentence.

### Core Idea
Every token asks:

> "Who should I look at to better understand myself?"

Every token computes its **own attention distribution**.

Example:

"The bank approved my loan."

Bank may attend to:
- bank : 0.40
- loan : 0.35
- approved : 0.18
- my : 0.05
- the : 0.02

Different tokens produce different attention distributions.

### Attention Matrix
- Rows = token asking ("Who should I attend to?")
- Columns = token being attended to.
- Every row is a separate attention distribution.

### Single Token Example
Prompt:

bank

Only one token exists.

Attention:

bank → bank = 1.0

With no surrounding context, the contextual representation changes very little.

### Purpose of Attention
Attention updates a token's representation using information from related tokens.

General Meaning
        ↓
Attention
        ↓
Context-Specific Meaning

---

## Lesson 7: Query, Key & Value (QKV)

### Why QKV?
The transformer must compute attention automatically instead of hardcoding relationships.

Embedding
    ↓
Query (Q)
Key (K)
Value (V)

Each embedding is projected into three learned vectors.

### Intuition

Query
- What information am I looking for?

Key
- What information do I provide?

Value
- What information should I contribute if selected?

### Computing Attention

Attention Score = Dot Product(Query, Key)

Higher score ⇒ stronger relationship.

### Updating a Token

1. Create Query of current token.
2. Compare with every Key.
3. Compute attention scores.
4. Use scores as weights.
5. Compute weighted sum of all Value vectors.
6. Produce updated representation.

Updated Representation = Σ(Attention × Value)

### Why Value?
- Query + Key decide WHO to attend to.
- Value carries WHAT information gets transferred.

### Why updating original embedding
An embedding is a token's general meaning, while an updated embedding (also called a contextual embedding or hidden representation) is that token's meaning in the context of the current sentence.
### Original Embedding vs Contextual Representation

Original Embedding
- Comes from embedding matrix.
- Fixed during inference.
- Represents general meaning learned during training.

Contextual Representation (Updated Embedding / Hidden State)
- Produced after attention.
- Depends on surrounding tokens.
- Represents meaning in the current sentence.
- Passed as input to the next transformer layer.

Example:

"The bank approved my loan."

bank
→ financial institution

"The fisherman sat near the bank."

bank
→ river bank

Same token.
Same embedding lookup.
Different contextual representations.

### Multi-Layer Refinement

Embedding Matrix
        ↓
Transformer Block 1
        ↓
Contextual Representation
        ↓
Transformer Block 2
        ↓
Richer Representation
        ↓
...
        ↓
Final Hidden Representation
        ↓
Next Token Prediction

The embedding matrix never changes during inference.
Only the contextual representations evolve through transformer layers.

### Key Takeaways
- Q searches.
- K describes.
- V carries information.
- Dot product measures relevance.
- Attention creates context-aware representations.
- The transformer reasons using contextual representations, not the original embeddings.
