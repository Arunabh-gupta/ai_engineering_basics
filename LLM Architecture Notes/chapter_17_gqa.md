# Chapter 17 — Grouped-Query Attention (GQA)

## 17.1 Motivation

We now have:

```text
MHA
→ Every Query head has its own K/V

MQA
→ All Query heads share one K/V
```

MQA gives a very small KV Cache but makes a strong sharing tradeoff.

The natural question:

> **Can we share K/V between Query heads without making every Query head share the exact same K/V?**

Yes: **Grouped-Query Attention (GQA).**

## 17.2 Basic Idea

Suppose there are 8 Query heads.

GQA might use:

```text
8 Query heads
2 Key heads
2 Value heads
```

Divide the Query heads into groups:

```text
Q₁ Q₂ Q₃ Q₄ → K₁ V₁

Q₅ Q₆ Q₇ Q₈ → K₂ V₂
```

> **GQA groups multiple Query heads together, with each group sharing its own Key and Value heads.**

## 17.3 MHA vs MQA vs GQA

### MHA

```text
Q₁ → K₁ V₁
Q₂ → K₂ V₂
...
Q₈ → K₈ V₈
```

### MQA

```text
Q₁ ─┐
Q₂ ─┤
...
Q₈ ─┘ → K₁ V₁
```

### GQA

```text
Q₁ Q₂ Q₃ Q₄ → K₁ V₁

Q₅ Q₆ Q₇ Q₈ → K₂ V₂
```

GQA is therefore a middle ground.

## 17.4 Why Does GQA Still Produce Different Attention Outputs?

Suppose:

```text
Q₁ Q₂ Q₃ Q₄ → K₁ V₁
```

The Query vectors remain different:

```text
Q₁ ≠ Q₂ ≠ Q₃ ≠ Q₄
```

Therefore:

```text
Q₁K₁ᵀ
Q₂K₁ᵀ
Q₃K₁ᵀ
Q₄K₁ᵀ
```

can all produce different attention scores.

Different scores lead to different attention weights.

Even though the Values are shared:

```text
O₁ = Softmax(Q₁K₁ᵀ)V₁
O₂ = Softmax(Q₂K₁ᵀ)V₁
```

and generally:

```text
O₁ ≠ O₂
```

## 17.5 Intuition

Imagine several people reading the same documents.

The documents are shared, but each person asks a different question:

```text
Question 1 → pricing
Question 2 → performance
Question 3 → security
Question 4 → reliability
```

A rough analogy:

```text
Shared K/V ≈ shared information representation
Different Q ≈ different questions
```

## 17.6 GQA and KV Cache

Suppose:

```text
8 Query heads
Sequence = 10,000 tokens
```

### MHA

```text
8 KV heads
```

### GQA

Suppose:

```text
2 KV heads
```

### MQA

```text
1 KV head
```

Therefore:

```text
MHA → 8 KV heads
GQA → 2 KV heads
MQA → 1 KV head
```

Relative to MHA, GQA with 2 KV heads gives a 4× reduction in K/V storage in this simplified comparison.

## 17.7 General Grouping

Let:

```text
H = number of Query heads
G = number of KV heads
```

Then each KV head is shared by:

\[
H/G
\]

Query heads.

Example:

```text
H = 8
G = 2
```

Then:

\[
8/2 = 4
\]

So:

```text
Q₁ Q₂ Q₃ Q₄ → KV₁
Q₅ Q₆ Q₇ Q₈ → KV₂
```

For straightforward grouping, the Query-head count is normally chosen to divide evenly by the KV-head count.

## 17.8 GQA Attention Computation

With:

```text
8 Query heads
2 KV heads
```

we have:

```text
Q₁ Q₂ Q₃ Q₄ → K₁ V₁
Q₅ Q₆ Q₇ Q₈ → K₂ V₂
```

First group:

```text
Q₁ × K₁ᵀ
Q₂ × K₁ᵀ
Q₃ × K₁ᵀ
Q₄ × K₁ᵀ
```

Then:

```text
Softmax(Q₁K₁ᵀ)V₁ → O₁
Softmax(Q₂K₁ᵀ)V₁ → O₂
Softmax(Q₃K₁ᵀ)V₁ → O₃
Softmax(Q₄K₁ᵀ)V₁ → O₄
```

Second group similarly produces:

```text
O₅ O₆ O₇ O₈
```

So we still have 8 attention outputs despite having only 2 KV heads.

## 17.9 MHA, GQA and MQA as a Spectrum

For 8 Query heads:

```text
MHA → 8 KV heads
GQA → 2 or 4 KV heads
MQA → 1 KV head
```

As KV heads decrease:

```text
KV heads ↓
    ↓
KV Cache ↓
    ↓
Memory/bandwidth ↓
```

But K/V sharing increases:

```text
KV sharing ↑
    ↓
K/V independence ↓
```

GQA provides a tunable middle point.

## 17.10 Important Terminology

Do not confuse:

```text
Query heads
```

with:

```text
KV heads
```

For example:

```text
8 Q heads
2 KV heads
```

does **not** mean there are only 2 attention heads.

There are still 8 Query heads and therefore 8 distinct attention computations.

A useful mental model:

> **The number of Query heads determines how many distinct attention patterns can be computed, while the number of KV heads determines how many independent K/V representations are stored.**

## 17.11 KV Cache Memory

A simplified relationship is:

```text
KV Cache Size
∝
Number of Layers
× Sequence Length
× Number of KV Heads
× Head Dimension
× 2
× Bytes per Element
```

The important variable for GQA is:

```text
Number of KV Heads
```

Reducing it directly reduces KV-cache storage.

For example:

```text
MHA: 32 KV heads
GQA: 8 KV heads
```

All else equal:

```text
GQA KV Cache ≈ 1/4 of MHA KV Cache
```

## 17.12 Why GQA Matters for Production Inference

If each request has a smaller cache:

```text
Smaller cache per request
        ↓
More requests fit in GPU memory
        ↓
Higher concurrency
```

GQA therefore affects:
- GPU memory usage
- memory bandwidth
- maximum context capacity
- concurrent request capacity
- inference efficiency

## 17.13 Training vs Inference

MQA and GQA are architectural choices learned during training, but their most obvious systems benefit appears during autoregressive inference.

During decoding:

```text
Token 1
Token 2
Token 3
...
Token N
```

the model repeatedly accesses the growing KV Cache.

Reducing the number of KV heads therefore reduces the amount of state that must be stored and accessed.

## 17.14 Full Evolution

### MHA

```text
Q₁ → K₁ V₁
Q₂ → K₂ V₂
...
Q₈ → K₈ V₈
```

Large KV Cache, maximum K/V independence.

### MQA

```text
Q₁ ─┐
Q₂ ─┤
...
Q₈ ─┘ → K V
```

Very small KV Cache, maximum K/V sharing.

### GQA

```text
Q₁ Q₂ Q₃ Q₄ → K₁ V₁
Q₅ Q₆ Q₇ Q₈ → K₂ V₂
```

Smaller KV Cache with more K/V diversity than MQA.

## 17.15 Final Mental Model

> **GQA keeps multiple Query heads but groups them so several Query heads share the same Key and Value heads.**

This gives:

```text
Fewer KV heads
      ↓
Smaller KV Cache
      ↓
Lower memory + bandwidth
```

while retaining:

```text
Multiple Query heads
      ↓
Multiple distinct attention patterns
```
