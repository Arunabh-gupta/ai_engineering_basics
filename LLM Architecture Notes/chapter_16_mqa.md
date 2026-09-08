# Chapter 16 — Multi-Query Attention (MQA)

## 16.1 Motivation

KV Cache becomes large because every attention head normally has its own Keys and Values.

With 8 attention heads under standard Multi-Head Attention:

```text
Head 1 → Q₁ K₁ V₁
Head 2 → Q₂ K₂ V₂
...
Head 8 → Q₈ K₈ V₈
```

Therefore:

```text
8 Query heads
8 Key heads
8 Value heads
```

The question behind MQA is:

> **Do we really need a separate K/V representation for every Query head?**

## 16.2 Multi-Query Attention

MQA keeps multiple Query heads but shares one Key head and one Value head.

For 8 Query heads:

```text
8 Q heads
1 K head
1 V head
```

The fundamental idea:

> **Multiple Query heads share the same Keys and Values.**

## 16.3 Why Does MQA Reduce KV Cache Memory?

Suppose:

```text
8 Query heads
8 KV heads
```

Then each token requires:

```text
8 K vectors
8 V vectors
```

With MQA:

```text
8 Query heads
1 KV head
```

Only:

```text
1 K vector
1 V vector
```

needs to be cached per token.

So in this simplified example, KV storage is reduced by 8×.

## 16.4 Why Can 8 Query Heads Still Produce Different Outputs?

Even though the K/V are shared:

```text
Q₁ ≠ Q₂ ≠ ... ≠ Q₈
```

Each Query interacts with the same K set differently:

\[
Q_1K^T
\]

\[
Q_2K^T
\]

These can produce different attention scores and therefore different attention weights.

Then:

\[
O_1=Softmax(Q_1K^T)V
\]

\[
O_2=Softmax(Q_2K^T)V
\]

Even though V is shared:

\[
O_1 \neq O_2
\]

because their attention weights are different.

## 16.5 Cross Question — Is One Shared Key Multiplied by Eight Queries?

The useful mental model is:

```text
             Shared K
                │
       ┌────────┼────────┐
       ↓        ↓        ↓
      Q₁       Q₂       Q₃ ... Q₈
       │        │        │
       ↓        ↓        ↓
   Q₁Kᵀ      Q₂Kᵀ      Q₃Kᵀ ...
```

For a real sequence, each Query is compared against the **whole sequence of Keys**.

The important point is that the same Key set is shared across all Query heads.

## 16.6 MQA and KV Cache

Standard MHA:

```text
KV Cache
├── Head 1 → K₁ V₁
├── Head 2 → K₂ V₂
...
└── Head 8 → K₈ V₈
```

MQA:

```text
KV Cache
└── Shared K V
```

while still having:

```text
Q₁ Q₂ ... Q₈
```

Therefore:

```text
MHA
→ many KV heads
→ large KV cache

MQA
→ one KV head
→ much smaller KV cache
```

## 16.7 Why Is MQA Useful During Decode?

During decoding, the current Query repeatedly accesses the cached Keys and Values.

A smaller cache means:

```text
Smaller KV Cache
      ↓
Less GPU memory
      ↓
Less K/V data to read
      ↓
Potentially better inference efficiency
```

This is particularly important because decode can be sensitive to memory bandwidth.

## 16.8 MQA Is a Tradeoff

MQA is not simply "MHA but better."

### MHA

```text
Many Q heads
Many K heads
Many V heads
```

Pros:
- More independent K/V representations
- Greater representational flexibility

Cons:
- Larger KV Cache

### MQA

```text
Many Q heads
One K head
One V head
```

Pros:
- Much smaller KV Cache
- Lower memory bandwidth requirements
- Potentially faster decoding

Cons:
- Less independent K/V representation capacity
- Potential quality tradeoff depending on architecture and training

## 16.9 MQA Leads Naturally to GQA

Suppose there are 8 Query heads.

MHA:

```text
8 Q + 8 KV
```

MQA:

```text
8 Q + 1 KV
```

What if we want something in between?

For example:

```text
8 Q + 2 KV
```

That is **Grouped-Query Attention (GQA)**.

## 16.10 Final Mental Model

```text
                 MQA

        8 different Queries
                 ↓
       Shared Key representation
                 ↓
       8 different attention patterns
                 ↓
       Shared Value representation
                 ↓
        8 different outputs
```

> **MQA retains multiple Query heads while sharing a single set of Keys and Values among them.**

The goal is to reduce KV-cache memory and bandwidth.
