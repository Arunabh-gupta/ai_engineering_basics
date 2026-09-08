# Chapter 15 — KV Cache

## 15.1 Why Do We Need KV Cache?

Autoregressive generation works one token at a time. When a new token is generated, previously generated tokens have not changed, so their Key and Value representations remain valid.

Instead of recomputing them at every generation step, we store them in a **KV Cache**.

```text
Previous tokens
      ↓
Previously computed K/V
      ↓
Store in KV Cache
      ↓
Reuse during future decoding
```

> **KV Cache stores the Keys and Values of previously processed tokens so they can be reused during autoregressive generation.**

## 15.2 Why Does the Current Query Matter?

For the current position 6:

```text
Q₆ · K₁
Q₆ · K₂
Q₆ · K₃
Q₆ · K₄
Q₆ · K₅
Q₆ · K₆
```

These produce attention scores.

After Softmax, the resulting weights are applied to:

```text
V₁ V₂ V₃ V₄ V₅ V₆
```

The current calculation does **not** need:

```text
Q₁ Q₂ Q₃ Q₄ Q₅
```

Those previous Queries were needed when calculating the attention outputs for their own positions.

Therefore:

```text
Current Q
    ↓
Cached K
    ↓
Attention Scores
    ↓
Attention Weights
    ↓
Cached V
    ↓
Attention Output
```

This is why the optimization is called **KV Cache**, rather than QKV Cache.

## 15.3 Cross Question — Does the Attention Score Only Need Keys?

Not exactly.

An attention score requires both the current Query and a Key:

\[
score_{i,j}=Q_iK_j^T
\]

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

The previous Queries are not needed for the current position's attention calculation.

## 15.4 KV Cache Exists at Every Transformer Layer

A Transformer has multiple layers:

```text
Layer 1
Layer 2
Layer 3
...
Layer 32
```

Each layer has its own attention mechanism and its own learned Q/K/V projection matrices.

Therefore, each layer has its own KV cache.

```text
Layer 1  → K/V for tokens 1...N
Layer 2  → K/V for tokens 1...N
...
Layer 32 → K/V for tokens 1...N
```

For 32 layers and 10,000 tokens, there are 32 layer-specific caches, each containing K/V entries across the 10,000-token sequence.

## 15.5 Why Does Every Layer Need Its Own KV Cache?

Each layer has its own projections:

\[
K=HW_K
\]

\[
V=HW_V
\]

For example:

```text
Layer 1:
H → W_K¹ → K¹
H → W_V¹ → V¹

Layer 2:
H → W_K² → K²
H → W_V² → V²
```

Therefore, the K/V representations from different layers are different.

Layer 1's K/V cannot simply be reused as Layer 2's K/V.

## 15.6 Prefill

Suppose:

```text
Prompt = 10,000 tokens
Model = 32 layers
```

During **prefill**, the entire prompt is processed through every layer.

```text
10,000 tokens
      ↓
Layer 1 → K/V for all 10,000 tokens
      ↓
Layer 2 → K/V for all 10,000 tokens
      ↓
...
      ↓
Layer 32 → K/V for all 10,000 tokens
```

After prefill:

```text
Layer 1  → K/V for tokens 1...10,000
Layer 2  → K/V for tokens 1...10,000
...
Layer 32 → K/V for tokens 1...10,000
```

> **Every transformer layer builds its own KV cache during prefill.**

It is not only the first layer.

## 15.7 Decode

After prefill, suppose the model generates token 10,001.

At Layer 1, the new token produces:

```text
Q₁₀₀₀₁
K₁₀₀₀₁
V₁₀₀₀₁
```

The new K/V are appended to Layer 1's existing cache.

The resulting representation moves to Layer 2, where Layer 2 computes its own new Q/K/V and appends its K/V to Layer 2's cache.

This continues through every layer.

After generating token 10,001:

```text
Layer 1  → K/V for 10,001 tokens
Layer 2  → K/V for 10,001 tokens
...
Layer 32 → K/V for 10,001 tokens
```

### Prefill vs Decode

```text
                 PREFILL              DECODE

Tokens          10,000             1 new token
Layer 1        process all          process 1
Layer 2        process all          process 1
...
Layer 32       process all          process 1
```

During decode, the current Query still attends to the complete cached history.

## 15.8 Why Does the Cache Grow?

Suppose the prompt contains 100 tokens.

```text
After prefill → 100 tokens cached
Generate 101  → 101 tokens cached
Generate 102  → 102 tokens cached
...
```

Every generated token becomes part of the context for future tokens.

Therefore:

```text
Sequence Length ↑
        ↓
KV Cache Size ↑
```

## 15.9 KV Cache Is a Memory-for-Computation Tradeoff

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

> **KV Cache trades GPU memory for faster inference.**

## 15.10 Does KV Cache Make Attention Constant-Time?

No.

KV Cache eliminates recomputation of previous K/V projections, but the current Query still needs to interact with the cached Keys.

For a 10-token context:

```text
Q_current → K₁...K₁₀
```

For a 10,000-token context:

```text
Q_current → K₁...K₁₀₀₀₀
```

So attention still has work that grows with context length.

KV Cache changes:

```text
Without:
Recompute old K/V + current attention

With:
Reuse old K/V + current attention
```

## 15.11 Why Long Contexts Are Expensive

Longer context means:

```text
More K/V entries
      ↓
Larger KV Cache
      ↓
More GPU memory
```

And during decode:

```text
More cached Keys
      ↓
More data to read/compare
```

So long-context inference creates both memory and memory-bandwidth/compute costs.

## 15.12 Final Mental Model

```text
Current Token
     ↓
Current Query Q
     ↓
Cached Keys K₁...Kₙ
     ↓
Attention Scores
     ↓
Softmax
     ↓
Attention Weights
     ↓
Cached Values V₁...Vₙ
     ↓
Attention Output
     ↓
FFN
     ↓
Next Layer
     ↓
...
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
New K → append
New V → append

Previous K/V → reuse
Previous Q   → not needed for current attention
```
