# AI Engineering Notes — Lessons 8–13

## Lesson 8 — Softmax

### Why Softmax?
Attention first produces raw scores/logits from Query–Key dot products.

Example:
```text
The        -1.2
Bank        2.3
Approved    0.8
My         -0.4
Loan        3.5
```

These are **not probabilities**:
- They can be negative.
- They do not sum to 1.

Softmax converts the raw scores into a probability distribution.

```text
Raw Attention Scores
        ↓
      Softmax
        ↓
Attention Probabilities
```

### Formula
```text
softmax(xᵢ) = exp(xᵢ) / Σ exp(xⱼ)
```

Example:
```text
Scores:  [2, 5, 7]
Softmax: [0.006, 0.118, 0.876]  approximately
```

Properties:
- Every output is between 0 and 1.
- Outputs sum to 1.
- Larger scores receive larger probabilities.

### Numerical Stability
Large scores can make `exp(score)` overflow.

Use:
```python
max_score = max(scores)
exp_scores = [math.exp(score - max_score) for score in scores]
```

Then divide each exponential by their sum.

Subtracting the same constant from every score does **not** change the final Softmax distribution because the common factor cancels during normalization. It is done for numerical stability.

### Important
Softmax does **not** convert embeddings into probabilities.

It converts:
```text
raw scores / logits → probability distribution
```

---

## Lesson 9 — Multi-Head Attention

### Why Multiple Heads?
A sentence can contain multiple relationships at the same time.

Example:
```text
The bank approved my loan yesterday.
```

Possible relationships:
- `bank ↔ loan`
- `approved ↔ loan`
- `approved ↔ yesterday`
- grammatical relationships

One attention head produces one attention distribution. Multiple heads allow the model to learn different relationships from the same hidden representations.

### Each Head
Every head has its own learned projections:
```text
Wq₁, Wk₁, Wv₁
Wq₂, Wk₂, Wv₂
...
```

The same hidden representation is projected differently for each head.

### The Transformer Does NOT Choose One Head
All heads contribute.

```text
Head 1 ─┐
Head 2 ─┤
Head 3 ─┤ → Concatenate → Output Projection (Wo)
...     ─┘
```

The output projection learns how to mix information from the different heads.

### Important Distinction
A head has:
1. Attention probabilities — which tokens it attends to.
2. Head output — the vector produced from its weighted Values.

"Weighting a head's contribution" generally means weighting/mixing its output, not modifying its internal attention probabilities.

---

## Lesson 10 — From Contextual Representations to Generation

After all transformer blocks, every token has a final hidden representation.

Example:
```text
H(The)
H(Bank)
H(Approved)
H(My)
```

These are also called:
- Hidden states
- Hidden representations
- Contextual representations

They are not the original embedding vectors.

### Last Token
For:
```text
The bank approved my
```

the final hidden state at the current last-token position contains information gathered from the preceding context through attention.

For next-token prediction:
```text
H(My)
  ↓
LM Head
  ↓
Vocabulary Logits
```

The model does **not** choose one attention head. The last token's hidden representation already contains information from all heads and all preceding transformer blocks.

### Vocabulary Logits
The LM Head maps the hidden representation to one score for every vocabulary token.

Toy example:
```text
loan       8.2
credit     6.7
bank       3.4
pizza     -2.1
elephant  -4.5
```

These are logits, not probabilities.

Then:
```text
Vocabulary Logits
        ↓
      Softmax
        ↓
Probability Distribution
```

### Autoregressive Generation
```text
"The bank approved my"
        ↓
predict "loan"
        ↓
"The bank approved my loan"
        ↓
predict next token
        ↓
repeat
```

The model generates one token at a time.

---

## Lesson 11 — Feed Forward Network (FFN)

### Purpose
Attention mainly answers:
> "Which information from other tokens should I use?"

The FFN then applies a learned **non-linear transformation** to each token's representation.

Mental model:
```text
Attention → gather information
FFN       → process/refine information
```

### Structure
```text
Hidden State
     ↓
Linear Layer
     ↓
Activation (e.g. GELU/ReLU)
     ↓
Linear Layer
     ↓
New Representation
```

### Important Distinction
Attention mixes information **between tokens**.

FFN processes each token **independently**.

```text
H(The)       → FFN → H'(The)
H(Bank)      → FFN → H'(Bank)
H(Approved)  → FFN → H'(Approved)
H(My)        → FFN → H'(My)
H(Loan)      → FFN → H'(Loan)
```

The FFN does not directly compare Bank with Loan; attention already handled token-to-token interaction.

### Other Names
- Feed Forward Network
- Position-wise Feed Forward Network
- MLP (Multi-Layer Perceptron)

---

## Lesson 12 — Residual Connections

### Purpose
Instead of completely replacing a representation after attention/FFN, the transformer adds the original representation back.

Conceptually:
```text
Output = Input + Transformation(Input)
```

Example:
```text
Input:
[2, 5, 1]

Attention output:
[0.5, -1, 2]

Residual:
[2, 5, 1] + [0.5, -1, 2]
= [2.5, 4, 3]
```

### Why?
Residual/skip connections:
- Preserve useful information.
- Provide shortcuts through deep networks.
- Improve gradient flow and optimization.
- Let a layer learn an incremental transformation instead of reconstructing everything.

Mental model:
> Keep what I already know and add what this layer learned.

The same principle is used around the FFN.

---

## Lesson 13 — Layer Normalization

### Purpose
Repeated transformations and residual additions can produce poorly scaled activations.

LayerNorm normalizes the features of each token's hidden representation so later computations operate on a stable scale.

Conceptually:
```text
Hidden Representation
        ↓
    LayerNorm
        ↓
Normalized Representation
```

LayerNorm operates across the features of an individual token's representation.

It includes learned scale and shift parameters.

### Conceptual Transformer Flow
```text
Input
  ↓
Attention
  ↓
Residual Add
  ↓
LayerNorm
```

Then:
```text
LayerNorm output
  ↓
FFN
  ↓
Residual Add
  ↓
LayerNorm
```

### Architecture Note
The exact ordering of LayerNorm and residual connections differs between transformer implementations (for example, pre-norm vs. post-norm). The core roles remain:
- Residual → preserve/combine information.
- LayerNorm → stabilize activations.

---

# Complete Transformer Block

The conceptual block we built is:

```text
                         INPUT HIDDEN STATES
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │   MULTI-HEAD ATTENTION   │
                    │                          │
                    │ Head 1 → Q K V → Attn    │
                    │ Head 2 → Q K V → Attn    │
                    │ Head 3 → Q K V → Attn    │
                    │ ...                      │
                    │                          │
                    │ Concatenate Heads        │
                    │          ↓               │
                    │ Output Projection (Wo)  │
                    └───────────┬──────────────┘
                                │
                                ▼
                         RESIDUAL ADD
                       (+ original input)
                                │
                                ▼
                          LAYER NORM
                                │
                                ▼
                    ┌──────────────────────────┐
                    │  FEED FORWARD NETWORK    │
                    │                          │
                    │ Linear                   │
                    │    ↓                     │
                    │ Activation               │
                    │    ↓                     │
                    │ Linear                   │
                    └───────────┬──────────────┘
                                │
                                ▼
                         RESIDUAL ADD
                    (+ previous representation)
                                │
                                ▼
                          LAYER NORM
                                │
                                ▼
                    OUTPUT HIDDEN STATES
```

## Zoom Into One Attention Head

```text
Token Hidden States
        │
        ├──→ Wq → Queries
        ├──→ Wk → Keys
        └──→ Wv → Values


Queries × Keysᵀ
        ↓
Raw Attention Scores / Logits
        ↓
Softmax
        ↓
Attention Weights
        ↓
Weighted Sum of Values
        ↓
Head Output
```

Multiple heads do this independently, then:
```text
Head outputs
    ↓
Concatenate
    ↓
Output Projection (Wo)
    ↓
Multi-Head Attention Output
```

---

# End-to-End Example

Prompt:
```text
The bank approved my loan
```

### 1. Tokenization
```text
The | bank | approved | my | loan
```

### 2. Token IDs
Each token becomes an integer ID.

### 3. Embedding Lookup
Each ID retrieves a vector from the embedding matrix.

The initial embedding is a general learned representation.

### 4. Q/K/V Projection
Each hidden representation is projected into Q, K and V.

### 5. Multi-Head Attention
Each head computes:
```text
Q × Kᵀ
    ↓
Raw scores
    ↓
Softmax
    ↓
Attention weights
    ↓
Weighted Values
```

Head outputs are concatenated and passed through `Wo`.

### 6. Residual + LayerNorm
The attention output is combined with the previous representation and normalized.

### 7. FFN
Each token is independently transformed:
```text
Linear → Activation → Linear
```

### 8. Residual + LayerNorm
The FFN output is added back to the previous representation and normalized.

### 9. Repeat
The resulting hidden states become the input to the next transformer block.

This happens through many blocks.

### 10. Final Hidden States
After the final block:
```text
H(The)
H(bank)
H(approved)
H(my)
H(loan)
```

### 11. LM Head
The relevant current/last-token hidden state is projected into vocabulary logits.

### 12. Softmax
Vocabulary logits become a probability distribution.

### 13. Decoding
A decoding strategy selects the next token.

### 14. Repeat
The selected token is appended and the generation process continues.

---

# Mental Model

The transformer can be reduced to four big ideas:

```text
1. Attention
   → What information should I gather?

2. FFN
   → How should I transform that information?

3. Residual + LayerNorm
   → Preserve information and keep representations stable.

4. LM Head + Decoding
   → Convert the final representation into the next token.
```

Another useful distinction:

```text
Embedding
   ↓
General learned representation

Transformer Blocks
   ↓
Contextual hidden representations

LM Head
   ↓
Vocabulary scores

Softmax + Decoding
   ↓
Next token
```

---

# Quick Revision Table

| Component | Main job |
|---|---|
| Tokenizer | Text → tokens |
| Token ID | Integer lookup key |
| Embedding Matrix | Token ID → initial vector |
| Q/K/V | Create three views of hidden states |
| Attention | Gather information between tokens |
| Softmax | Scores → probability distribution |
| Multi-Head Attention | Learn multiple relationships/perspectives |
| Output Projection | Mix information from heads |
| Residual Connection | Preserve/add information |
| LayerNorm | Stabilize hidden representations |
| FFN | Non-linear per-token transformation |
| Transformer Block | Attention + FFN + residual/normalization structure |
| Hidden State | Contextual representation at a token position |
| LM Head | Hidden state → vocabulary logits |
| Decoding | Choose the next token |

---

# What Comes Next

Before moving deeply into practical LLM engineering, the remaining generation-side concepts are:

1. **Causal Masking** — why GPT cannot look into future tokens.
2. **LM Head & Vocabulary Projection** — how hidden states become vocabulary logits.
3. **Autoregressive Generation** — how one token becomes the next input.
4. **Greedy Decoding**
5. **Temperature**
6. **Top-k Sampling**
7. **Top-p / Nucleus Sampling**
8. **KV Cache** — the major inference optimization.
9. **Training vs. Inference**

After that, we transition from:

```text
How does an LLM work internally?
```

to:

```text
How do I actually build AI systems using LLMs?
```

That is where we'll start working with real LLM APIs, structured outputs, tool/function calling, RAG, vector databases, agents, evaluation, caching, latency, cost, and production architecture.
