# AI Engineering Notes

## Chapter 15 — KV Cache

### 15.1 Why Do We Need KV Cache?

Autoregressive generation works one token at a time.

```text
The bank approved my
          ↓
        loan
          ↓
The bank approved my loan
          ↓
      yesterday
```

At every step, the model needs to predict the next token.

Recall attention:

```text
Hidden States
      │
      ├──→ Wq → Queries
      ├──→ Wk → Keys
      └──→ Wv → Values
```

The important observation is:

> When a new token is generated, previously generated tokens have not changed.

Therefore, their Keys and Values are still valid.

**KV Cache stores those previously computed Keys and Values so they can be reused instead of recomputed.**

---

### 15.2 The Core Idea

Suppose the context is:

```text
The bank approved my
```

We have:

```text
The       → K₁, V₁
bank      → K₂, V₂
approved  → K₃, V₃
my        → K₄, V₄
```

After generating `loan`, the new token produces:

```text
Q₅
K₅
V₅
```

The previous K/V vectors are reused:

```text
K-cache: K₁ K₂ K₃ K₄ K₅
V-cache: V₁ V₂ V₃ V₄ V₅
```

The next token can therefore use the current Query against the cached history.

---

### 15.3 Why Is the Current Query Enough?

For the current position 6:

```text
Q₆ · K₁
Q₆ · K₂
Q₆ · K₃
Q₆ · K₄
Q₆ · K₅
Q₆ · K₆
```

These produce the current attention scores.

After Softmax, the resulting attention weights are applied to:

```text
V₁ V₂ V₃ V₄ V₅ V₆
```

to produce the current attention output.

We do not need:

```text
Q₁ Q₂ Q₃ Q₄ Q₅
```

for the current attention calculation.

Those previous Queries were needed when calculating the attention outputs for their own positions.

The current calculation needs:

```text
Current Query
      ↓
Cached Keys
      ↓
Attention Scores
      ↓
Attention Weights
      ↓
Cached Values
      ↓
Attention Output
```

---

### 15.4 Cross Question — Does the Attention Score Only Need Keys?

Not exactly.

An attention score requires the **current Query and a Key**:

\[
score_{i,j} = Q_i \cdot K_j
\]

For position 6:

```text
Q₆ · K₁
Q₆ · K₂
...
Q₆ · K₆
```

So:

```text
Query + Key → Attention Score
```

Then:

```text
Attention Scores
      ↓
Softmax
      ↓
Attention Weights
```

and:

```text
Attention Weights × Values
      ↓
Attention Output
```

The important point is that previous Queries are not involved in calculating the current position's attention output.

---

### 15.5 Why Is It Called KV Cache?

Because the reusable information is:

```text
K = Keys
V = Values
```

The Query is different.

For every new token, we need its current Query to ask:

> Which previous tokens should I attend to?

But the previous tokens' Keys and Values can be reused.

So:

```text
Current Q
    ↓
compare with cached K
    ↓
attention weights
    ↓
retrieve information from cached V
```

This is why the optimization is called **KV Cache**, rather than QKV Cache.

---

## 15.6 KV Cache Exists at Every Transformer Layer

A transformer has multiple layers:

```text
Transformer
│
├── Layer 1
├── Layer 2
├── Layer 3
├── ...
└── Layer 32
```

Every layer has its own attention mechanism and its own learned Q/K/V projections.

Therefore, every layer has its own KV cache.

A useful way to think about the structure is:

```text
Layer 1  → K/V for tokens 1...N
Layer 2  → K/V for tokens 1...N
Layer 3  → K/V for tokens 1...N
...
Layer 32 → K/V for tokens 1...N
```

So there are **32 layer-specific caches**, not 32 independent cache objects for every token.

The sequence dimension of each cache grows as more tokens are processed.

---

### 15.7 Why Does Every Layer Need Its Own KV Cache?

Each layer has its own projection matrices:

\[
Q = HW_Q
\]

\[
K = HW_K
\]

\[
V = HW_V
\]

For example:

```text
Layer 1:
H → W_K¹ → K¹
H → W_V¹ → V¹
```

while:

```text
Layer 2:
H → W_K² → K²
H → W_V² → V²
```

Therefore, the K/V vectors produced at different layers are different representations.

Layer 1's K/V cannot simply be used as Layer 2's K/V.

Each layer therefore maintains its own K/V history.

---

## 15.8 Cross Question — What Happens During Prefill?

Suppose:

```text
Prompt = 10,000 tokens
Model = 32 transformer layers
```

The prompt passes through every transformer layer.

During Layer 1, K/V information is computed for all 10,000 tokens:

```text
Layer 1:
K₁ ... K₁₀₀₀₀
V₁ ... V₁₀₀₀₀
```

Then the resulting representations move to Layer 2.

Layer 2 computes a different set of K/V vectors for those same token positions.

This continues through Layer 32.

Therefore, after prefill:

```text
Layer 1  → K/V for tokens 1...10,000
Layer 2  → K/V for tokens 1...10,000
...
Layer 32 → K/V for tokens 1...10,000
```

### Answer

> **During prefill, every transformer layer builds its own KV cache for the entire prompt.**

It is not only the first layer that is pre-filled.

---

## 15.9 Cross Question — What Happens During Decode?

After prefill, suppose we generate token 10,001.

The cache already contains K/V for:

```text
tokens 1...10,000
```

At Layer 1, the new token produces:

```text
Q₁₀₀₀₁
K₁₀₀₀₁
V₁₀₀₀₁
```

The new K/V are appended to Layer 1's cache.

Then the new token's representation moves to Layer 2.

At Layer 2, we again compute the new token's:

```text
Q₁₀₀₀₁
K₁₀₀₀₁
V₁₀₀₀₁
```

using Layer 2's own projections, and append its K/V to Layer 2's cache.

This continues through Layer 32.

After generating token 10,001:

```text
Layer 1  → K/V for 10,001 tokens
Layer 2  → K/V for 10,001 tokens
...
Layer 32 → K/V for 10,001 tokens
```

For token 10,002, the same process repeats.

---

## 15.10 Prefill vs Decode

This distinction is fundamental.

### Prefill

The model has an existing prompt.

For a 10,000-token prompt:

```text
Layer 1  → process all 10,000 tokens
Layer 2  → process all 10,000 tokens
...
Layer 32 → process all 10,000 tokens
```

Every layer builds K/V entries for the entire prompt.

### Decode

The model is generating new tokens.

For each new token:

```text
Current token
     ↓
Layer 1
     ↓
Layer 2
     ↓
...
Layer 32
```

At each layer, only the new token's K/V are calculated.

The previous K/V are reused.

So:

```text
                 PREFILL              DECODE

Tokens          10,000             1 new token
                   ↓                    ↓
Layer 1        process all          process 1
Layer 2        process all          process 1
Layer 3        process all          process 1
...
Layer 32       process all          process 1
```

But during decode, the current Query still attends to the entire cached history:

```text
Q₁₀₀₀₁
   ↓
K₁ ... K₁₀₀₀₁
   ↓
Attention Scores
   ↓
Attention Weights
   ↓
V₁ ... V₁₀₀₀₁
   ↓
Attention Output
```

Therefore:

> Decode processes only the new token through the transformer, but that token still attends to the previous context through the cached K/V.

---

## 15.11 Why Does the KV Cache Grow?

Suppose the prompt contains:

```text
100 tokens
```

After prefill:

```text
KV Cache → 100 tokens
```

Generate token 101:

```text
KV Cache → 101 tokens
```

Generate token 102:

```text
KV Cache → 102 tokens
```

and so on.

Every generated token becomes part of the context for future tokens.

Therefore:

```text
Sequence Length ↑
        ↓
KV Cache Size ↑
```

The cache grows because future tokens may need to attend to all previous tokens.

---

## 15.12 KV Cache Is a Memory-for-Computation Tradeoff

Without KV Cache:

```text
Less memory
    ↓
More repeated computation
```

With KV Cache:

```text
More memory
    ↓
Less repeated computation
```

Therefore:

> **KV Cache trades GPU memory for faster inference.**

This is the main systems insight behind the optimization.

---

## 15.13 Does KV Cache Make Attention Constant-Time?

No.

KV Cache removes the need to recompute previous K/V projections, but the current Query still needs to interact with the cached Keys.

For a short context:

```text
Q_current → K₁...K₁₀
```

For a long context:

```text
Q_current → K₁...K₁₀₀₀₀
```

So the current attention calculation still grows with context length.

The optimization is:

```text
Without KV Cache:
recompute old K/V
+
calculate current attention

With KV Cache:
reuse old K/V
+
calculate current attention
```

So KV Cache does not make attention free or independent of sequence length.

It eliminates a large amount of redundant computation.

---

## 15.14 Why Long Contexts Are Expensive

If:

```text
Context = 1,000 tokens
```

the cache stores K/V information for 1,000 tokens at every layer.

If:

```text
Context = 100,000 tokens
```

the cache is roughly 100× larger along the sequence dimension, all else being equal.

Therefore:

```text
Longer context
      ↓
More K/V entries
      ↓
Larger KV Cache
      ↓
More GPU memory
```

There is also a decode-time cost:

```text
Longer context
      ↓
More cached Keys to read/compare
      ↓
More work for the current Query
```

So long-context inference creates both:

```text
Memory cost
+
Compute / memory-bandwidth cost
```

---

## 15.15 Complete KV Cache Mental Model

```text
                    AUTOREGRESSIVE GENERATION

                         Current Token
                              ↓
                           Query Q
                              ↓
                    ┌─────────────────┐
                    │   Cached Keys   │
                    │ K₁ K₂ K₃ ... Kₙ │
                    └─────────────────┘
                              ↓
                       Attention Scores
                              ↓
                       Attention Weights
                              ↓
                    ┌─────────────────┐
                    │ Cached Values   │
                    │ V₁ V₂ V₃ ... Vₙ │
                    └─────────────────┘
                              ↓
                       Attention Output
                              ↓
                             FFN
                              ↓
                         Next Layer
                              ↓
                            ...
                              ↓
                       Final Hidden State
                              ↓
                           LM Head
                              ↓
                           Logits
                              ↓
                          Decoding
                              ↓
                        Next Token
```

At every layer:

```text
New K → append to K Cache
New V → append to V Cache
```

while:

```text
Previous K/V → reuse
Previous Q   → not required for the current attention calculation
```

---

## 15.16 The Most Important Mental Model

Do not reduce KV Cache to the sentence:

> "KV Cache stores K and V."

The deeper idea is:

> **Autoregressive generation adds one new token at each step, while the K/V representations of previous tokens remain useful and unchanged. Therefore, we store those previous K/V representations and reuse them instead of recomputing them.**

Because each transformer layer has its own attention projections:

```text
Layer 1 → its own KV Cache
Layer 2 → its own KV Cache
...
Layer N → its own KV Cache
```

During prefill:

```text
Every layer
→ builds K/V for the entire prompt
```

During decode:

```text
Every layer
→ computes K/V only for the new token
→ appends them to its cache
→ uses cached K/V for previous context
```

---

## 15.17 Where We Go Next

Now that the basic KV Cache mechanism is clear, the next systems question is:

> **Why does KV Cache consume so much GPU memory, and how can transformer architectures reduce that memory requirement?**

This leads naturally to:

```text
Multi-Head Attention
        ↓
Many KV heads
        ↓
Large KV Cache
        ↓
Can Query heads share K/V?
        ↓
Multi-Query Attention (MQA)
        ↓
Grouped-Query Attention (GQA)
```

Later, this foundation leads to production serving concepts such as:

```text
KV Cache Memory Management
        ↓
Paged Attention
        ↓
Continuous Batching
        ↓
Efficient LLM Serving
```
