# Chapter 18 — Paged Attention

## 18.1 Motivation

KV Cache tells us **what** to store:

```text
Keys + Values
```

MQA/GQA reduce **how much** K/V data we need.

But a new systems problem appears:

```text
Many requests
      ↓
Different context lengths
      ↓
Different generation speeds
      ↓
Growing KV caches
      ↓
Dynamic GPU memory allocation
```

The question becomes:

> **How should the KV Cache be organized in GPU memory efficiently?**

This is where Paged Attention / paged KV-cache management comes in.

## 18.2 Why Is One Large Contiguous Allocation Awkward?

Imagine GPU memory as a sequence of blocks:

```text
[1][2][3][4][5][6][7][8][9][10]
```

Suppose:

```text
A needs 5 blocks
B needs 4 blocks
C needs 3 blocks
D needs 2 blocks
```

Initially:

```text
[A][A][A][A][A][B][B][B][B][C][C][C][D][D]
```

Now requests finish at different times.

If B finishes:

```text
[A][A][A][A][A][ ][ ][ ][ ][C][C][C][D][D]
```

If D then finishes:

```text
[A][A][A][A][A][ ][ ][ ][ ][C][C][C][ ][ ]
```

Free memory is distributed across holes.

The problem is not necessarily total free memory.

The problem is **contiguity**.

A new request may need several blocks together, but the available blocks may be scattered.

This is **external fragmentation**.

## 18.3 Why Does Fragmentation Happen Naturally?

LLM requests have different lengths and lifetimes.

For example:

```text
A → long conversation
B → short question
C → medium conversation
D → short question
```

Their lifetimes may look like:

```text
A  ████████████████████████████
B  ███████
C  █████████████████
D  █████
```

Short requests finish earlier.

Their memory is freed while long requests remain alive.

As new requests arrive, their allocations fill different holes.

Over time:

```text
[A][ ][B][ ][C][ ][ ][D][C][ ][E][ ]
```

Memory becomes interleaved.

This creates fragmentation.

## 18.4 A Growing KV Cache Makes Contiguous Allocation Even More Awkward

Suppose Request A starts with a KV Cache for:

```text
1,000 tokens
```

and later grows to:

```text
2,000 tokens
```

If A needs one contiguous region, the system ideally wants free memory immediately after A.

But it may look like:

```text
[A][A][A][A][B][B][B][ ][ ][ ]
```

A cannot simply expand into B's occupied region.

Two basic options:

### Option 1 — Move A

Move A to a larger contiguous region.

This means copying a potentially large KV Cache.

### Option 2 — Find another contiguous region

Allocate a new large region elsewhere.

This becomes increasingly difficult as memory becomes fragmented.

## 18.5 The Key Idea: Fixed-Size Blocks

Paged Attention avoids requiring a request's entire KV Cache to be physically contiguous.

Instead, divide KV memory into fixed-size blocks:

```text
[Block 0]
[Block 1]
[Block 2]
[Block 3]
[Block 4]
...
```

A request can use blocks located anywhere.

For example:

```text
Request A:

Logical Block 0 → Physical Block 7
Logical Block 1 → Physical Block 2
Logical Block 2 → Physical Block 15
```

The logical sequence remains:

```text
Block 0 → Block 1 → Block 2
```

but physically the data may be:

```text
7 → 2 → 15
```

## 18.6 Logical vs Physical Memory

The central concept:

### Logical view

The model sees:

```text
Token 1
Token 2
...
Token N
```

organized into logical blocks.

### Physical view

GPU memory might contain:

```text
Physical Block 7
Physical Block 2
Physical Block 15
...
```

A mapping connects them:

```text
Logical KV Block
      ↓
Block Table
      ↓
Physical GPU Block
```

For example:

```text
Logical Block 0 → Physical Block 7
Logical Block 1 → Physical Block 2
Logical Block 2 → Physical Block 15
```

This is conceptually similar to virtual memory.

## 18.7 Why Does Block Allocation Help?

Suppose the GPU has free blocks scattered throughout memory:

```text
[A][ ][B][ ][C][ ][ ][D]
```

A contiguous allocator might say:

> "I need 4 adjacent blocks."

A block-based allocator says:

> "I need 4 free blocks."

It can take:

```text
Physical Block 1
Physical Block 3
Physical Block 5
Physical Block 6
```

and map them to:

```text
Request E:

Logical 0 → Physical 1
Logical 1 → Physical 3
Logical 2 → Physical 5
Logical 3 → Physical 6
```

The physical blocks do not need to be adjacent.

That is the fundamental reason block-based KV-cache allocation is useful.

## 18.8 Capacity vs Contiguity

This distinction is crucial.

### Capacity question

Do we have enough total free memory?

```text
Free = 10 GB
Need = 5 GB

→ Yes
```

### Contiguity question

Do we have 5 GB next to each other?

Suppose:

```text
Free regions:
2 GB + 1 GB + 3 GB + 4 GB
```

Total:

```text
10 GB
```

But largest contiguous region:

```text
4 GB
```

Therefore:

```text
Enough total memory?       YES
Enough contiguous memory?  NO
```

That is fragmentation.

Paged/block allocation largely removes the requirement for the second condition.

## 18.9 Dynamic Allocation

Suppose a request begins with:

```text
16 tokens
```

Allocate one block.

As it grows:

```text
32 tokens → 2 blocks
48 tokens → 3 blocks
64 tokens → 4 blocks
```

The system does not need to know the final sequence length in advance.

It simply allocates additional blocks as needed.

This avoids repeatedly moving a large growing KV Cache.

## 18.10 What Happens When a Request Finishes?

Suppose Request A owns:

```text
Physical blocks:
3
7
12
19
```

When A finishes:

```text
3  → FREE
7  → FREE
12 → FREE
19 → FREE
```

Those blocks return to a global pool.

Another request can use them independently.

This is much more flexible than requiring every request to occupy one large contiguous region.

## 18.11 The Block Table

The system maintains a mapping such as:

```text
Request A

Logical Block    Physical Block
     0                 7
     1                 2
     2                15
```

The attention kernel uses this mapping to find the K/V data belonging to each logical part of the sequence.

The model can therefore work with a logically continuous sequence even when the physical storage is scattered.

## 18.12 Does Paged Attention Change Attention Mathematics?

No.

The mathematical operation remains:

\[
Attention(Q,K,V)
=
Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

Paged Attention primarily changes:

> **How the K/V tensors are stored and accessed in GPU memory.**

It does not fundamentally change:
- Query computation
- Key computation
- Value computation
- Attention scores
- Softmax
- Attention weights

The difference is:

```text
Before:
Logical KV sequence
      ↓
Contiguous physical memory

After:
Logical KV sequence
      ↓
Block table
      ↓
Non-contiguous physical blocks
```

## 18.13 Paged Attention vs KV Cache

These concepts solve different problems.

### KV Cache

Answers:

> What information should we store?

Answer:

```text
Keys + Values
```

### Paged Attention

Answers:

> How should that stored information be organized and accessed efficiently?

Answer:

```text
Fixed-size blocks
+
logical-to-physical mapping
```

So:

```text
KV Cache
→ caching strategy

Paged Attention
→ memory-management/access strategy
```

They are complementary.

## 18.14 Connection to GQA

The last three chapters attack different problems.

### KV Cache

```text
Previous K/V
      ↓
Store and reuse
```

### MQA/GQA

```text
Reduce number of KV heads
      ↓
Reduce amount of data that must be cached
```

### Paged Attention

```text
Divide the remaining cache into blocks
      ↓
Allocate dynamically
      ↓
Reuse freed blocks
```

> **MQA/GQA reduce WHAT needs to be cached. Paged Attention improves HOW the cache is stored and managed.**

## 18.15 Example

Suppose:

```text
32 transformer layers
32 Query heads
8 KV heads (GQA)
10,000-token context
```

Each layer needs K/V information for:

```text
8 KV heads × 10,000 tokens
```

Instead of treating this as one large contiguous region, the KV data can be divided into fixed-size blocks.

If each block holds 16 token positions:

```text
10,000 / 16 ≈ 625 blocks
```

ignoring the final partial block.

These blocks can be physically scattered.

The block table keeps track of where each logical block is stored.

## 18.16 Decode With Paged KV Cache

Suppose the model is generating token 10,001.

The new token produces:

```text
Q
K
V
```

The new K/V must be appended to the logical sequence.

If the current block is full:

```text
Allocate a free physical block
```

Then update the block table:

```text
Logical Block 625
        ↓
Physical Block 812
```

The next tokens can continue filling that block.

No large contiguous allocation or cache movement is required.

## 18.17 Fixed-Size Blocks

Fixed-size blocks simplify memory management.

Instead of asking:

```text
"I need exactly X megabytes of contiguous GPU memory."
```

the system can ask:

```text
"Give me one more KV block."
```

This makes it easy to maintain a pool of reusable blocks.

The final partially filled block can still contain some unused capacity. This is a form of internal fragmentation, but it is controlled and much smaller than the problem of requiring large contiguous allocations.

## 18.18 Shared Prefixes

Block-based KV management can also enable reuse of identical prefixes.

Suppose two requests begin with the same prompt:

```text
Request A:
You are a helpful assistant. Explain...

Request B:
You are a helpful assistant. Explain...
```

If the prefix is identical and safe to share, the same physical KV blocks can potentially be reused:

```text
          Shared Prefix KV Blocks
                 │
          ┌──────┴──────┐
          ↓             ↓
      Request A      Request B
```

The requests then diverge only when their sequences diverge.

## 18.19 Connection to Continuous Batching

Consider requests with different lengths:

```text
A → finishes in 10 tokens
B → finishes in 100 tokens
C → finishes in 50 tokens
```

A production server wants to dynamically add and remove requests as they arrive and finish.

This is **continuous batching**.

```text
Request A ─────→ finish
Request B ─────────────────────→ finish
Request C ───────────────→ finish
                  ↑
New request D ────┘
```

Efficient block-based KV management makes this dynamic allocation much easier.

Continuous batching will be covered separately.

## 18.20 Final Mental Model

### KV Cache

```text
WHAT do we store?
→ Keys + Values
```

### MQA

```text
HOW MUCH K/V do we need?
→ One KV head shared across Query heads
```

### GQA

```text
HOW MUCH K/V do we need?
→ Several KV groups shared across Query heads
```

### Paged Attention

```text
HOW do we organize the K/V memory?
→ Fixed-size blocks + logical-to-physical mapping
```

### Continuous Batching

```text
HOW do we serve many requests efficiently?
→ Dynamically change the active batch as requests arrive/finish
```

> **Paged Attention does not eliminate the KV Cache. It eliminates the requirement that each request's KV Cache occupy one large contiguous physical region.**

### Cross Question

Why is a large contiguous KV-cache allocation problematic when requests have different lengths and finish at different times?

The key is to distinguish:

```text
Total free memory
vs.
Largest contiguous free region
```

For example:

```text
Free regions:
2 GB + 1 GB + 3 GB + 4 GB

Total free = 10 GB
Largest contiguous region = 4 GB
```

A request needing 5 GB cannot fit contiguously despite 10 GB being free.

With block-based allocation, the request can use multiple free blocks independently.

That is the fundamental reason paged KV-cache management is useful.
