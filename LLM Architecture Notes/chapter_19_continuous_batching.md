# Chapter 19 — Continuous Batching

## 19.1 Why Do We Need Batching?

Suppose several users send requests to an LLM:

```text
Request A: "Explain transformers"
Request B: "What is attention?"
Request C: "Write a Python function"
```

Instead of running each request completely separately, we can process them together:

```text
A ─┐
B ─┼──→ GPU
C ─┘
```

This is **batching**.

GPUs are designed to perform many similar operations in parallel, so batching can improve GPU utilization and throughput.

---

## 19.2 The Problem With Static Batching

Suppose:

```text
Request A → generates 10 tokens
Request B → generates 100 tokens
Request C → generates 50 tokens
```

A static batch might keep:

```text
A B C
```

together throughout generation.

After A finishes:

```text
A → DONE
B → still generating
C → still generating
```

The capacity associated with A may become underutilized. A new request may be waiting even though useful capacity has become available.

---

## 19.3 Why LLM Generation Makes This Problem Particularly Important

LLM generation is autoregressive:

```text
Token 1
   ↓
Token 2
   ↓
Token 3
   ↓
...
```

Different requests can require very different numbers of generated tokens:

```text
A → 20 tokens
B → 2,000 tokens
C → 150 tokens
D → 700 tokens
```

Therefore, requests naturally finish at different times.

A static batch assumes the batch members will progress together. LLM requests often do not.

---

## 19.4 Continuous Batching

Continuous batching changes the strategy.

Instead of treating a batch as fixed, the inference server continuously manages the set of active requests.

Requests can:

- enter the active workload
- generate tokens
- finish
- leave
- be replaced by new requests

Conceptually:

```text
Batch 1:
[A][B][C]

Batch 2:
[A][B][C][D]

Batch 3:
[A][B][D][E]

Batch 4:
[B][D][E][F]
```

The active batch is continuously changing.

> **Continuous batching dynamically changes the active set of requests during inference instead of waiting for an entire fixed batch to finish.**

---

## 19.5 Concrete Example

Suppose:

```text
A → needs 3 tokens
B → needs 6 tokens
C → needs 4 tokens
```

Initially:

```text
[A B C]
```

After several decode steps, A finishes:

```text
A → DONE
B → active
C → active
```

If D is waiting, the server can bring D into the active workload:

```text
[B C D]
```

The system does not need to wait for B and C to finish before using the freed capacity.

---

## 19.6 Why Paged Attention Helps Continuous Batching

Each request has its own KV cache:

```text
Request A → KV_A
Request B → KV_B
Request C → KV_C
```

With paged KV-cache management, the cache is divided into blocks.

When A finishes:

```text
A's KV blocks
      ↓
FREE
```

Those blocks return to the memory pool.

When D enters:

```text
D
↓
Allocate available KV blocks
```

So:

```text
Paged Attention
        +
Continuous Batching
```

work naturally together.

Paged memory management handles the **KV-cache memory**.

Continuous batching handles the **active requests**.

---

## 19.7 Static vs Continuous Batching

### Static batching

```text
Requests arrive
      ↓
Create batch
      ↓
Process batch
      ↓
Wait for batch members
      ↓
Batch finishes
      ↓
Create next batch
```

### Continuous batching

```text
Requests arrive
      ↓
Add to active pool
      ↓
Generate tokens
      ↓
Some finish
      ↓
Remove them
      ↓
Add new requests
      ↓
Continue generating
```

The key difference:

> **Static batching treats the batch as relatively fixed; continuous batching dynamically changes the active set of requests.**

---

## 19.8 What Happens During a Decode Step?

Suppose four requests are active:

```text
A B C D
```

At a decode iteration, the server conceptually asks for the next token for each active sequence.

Each request has its own KV cache:

```text
A → KV_A
B → KV_B
C → KV_C
D → KV_D
```

The GPU processes the active requests together.

The requests are batched for computation, but their contexts remain separate.

---

## 19.9 Cross Question — Do Requests Share Their KV Caches?

No.

Suppose:

```text
Batch:
A B C
```

This does **not** mean their contexts are merged.

Each request maintains its own logical sequence:

```text
A → tokens belonging to A
B → tokens belonging to B
C → tokens belonging to C
```

and its own KV cache:

```text
KV_A
KV_B
KV_C
```

Batching means the GPU executes operations for multiple independent requests together.

It does not mean their attention contexts are mixed.

---

## 19.10 Why Does Continuous Batching Improve Throughput?

Suppose a GPU can effectively keep four requests active:

```text
[A B C D]
```

If A finishes:

```text
[_ B C D]
```

a static approach may leave that capacity underutilized.

Continuous batching can replace A with another waiting request:

```text
[E B C D]
```

Therefore:

```text
GPU utilization ↑
        ↓
Useful work per unit time ↑
        ↓
Throughput ↑
```

---

## 19.11 Throughput vs Latency

### Throughput

How much work the system completes per unit time.

Example:

```text
500 requests/second
```

### Latency

How long an individual request takes.

Example:

```text
2 seconds
```

Continuous batching is primarily a **throughput and GPU-utilization optimization**, although scheduling decisions can also affect individual request latency.

A production server must balance:

```text
Throughput
+
Latency
```

---

## 19.12 Continuous Batching Does Not Mean Infinite Batch Size

The GPU has finite resources.

GPU memory is consumed by:

```text
Model weights
+
KV Cache
+
Activations
+
Runtime buffers
```

Therefore, requests cannot be added indefinitely.

Eventually:

```text
GPU memory
      ↓
FULL
```

The inference system therefore needs a **scheduler**.

---

## 19.13 The Scheduler

Conceptually:

```text
Incoming Requests
        ↓
      Queue
        ↓
    Scheduler
        ↓
Active Requests
        ↓
       GPU
```

The scheduler decides:

- which waiting requests should start
- which requests remain active
- which requests have finished
- how many requests can fit
- when new requests can enter

Therefore:

```text
Continuous Batching
        +
Scheduler
```

work together.

---

## 19.14 Prefill and Decode Are Different Workloads

### Prefill

The entire prompt is processed:

```text
Prompt:
1 2 3 4 5 ... N

→ process many tokens
```

### Decode

One new token is generated per active request per iteration:

```text
A → one new token
B → one new token
C → one new token
```

Therefore, their computational characteristics are different.

---

## 19.15 Why Prefill Can Be Compute-Heavy

Suppose a request contains:

```text
10,000-token prompt
```

During prefill, many tokens are processed through the Transformer. This can heavily use GPU compute.

During decode:

```text
one new token/request/step
```

the workload can become more sensitive to memory access, especially because the current Query repeatedly accesses the growing KV cache.

Conceptually:

```text
Prefill
→ lots of token computation

Decode
→ repeated KV-cache access
```

---

## 19.16 The Prefill-Decode Scheduling Problem

Suppose:

```text
Request A
→ huge 10,000-token prompt
```

while:

```text
Requests B, C, D
→ already decoding
```

If the server starts A's large prefill without considering B, C and D, A can consume substantial GPU resources.

The scheduler therefore needs to balance:

```text
New request prefills
        vs
Existing request decodes
```

This becomes important in more sophisticated inference engines.

---

## 19.17 Continuous Batching + Paged Attention

Suppose a server has many users.

Each request has:

```text
Prompt
+
Generated tokens
+
KV Cache
```

The system can combine several optimizations.

### GQA

Reduces:

```text
KV Cache size
```

### Paged Attention

Manages:

```text
KV Cache blocks in GPU memory
```

### Continuous Batching

Manages:

```text
Which requests are actively being processed
```

So:

```text
                  Incoming Requests
                         ↓
                       Queue
                         ↓
                     Scheduler
                         ↓
                Continuous Batching
                         ↓
             ┌───────────┼───────────┐
             ↓           ↓           ↓
             A           B           C
             ↓           ↓           ↓
            KV          KV          KV
             ↓           ↓           ↓
                  Paged KV Blocks
                         ↓
                        GPU
```

---

## 19.18 What Happens When a Request Finishes?

Follow one request:

```text
Request A
   ↓
Active workload
   ↓
Generate token
   ↓
Generate token
   ↓
Generate token
   ↓
EOS / stop condition
```

Then:

```text
A → DONE
```

The server can:

1. remove A from the active set
2. release A's KV-cache blocks
3. return those blocks to the free pool
4. select a waiting request
5. allocate memory for it
6. add it to the active workload

Conceptually:

```text
A finishes
    ↓
Free A's KV blocks
    ↓
New request E
    ↓
Allocate available blocks
    ↓
E joins active workload
```

---

## 19.19 Do Requests Need to Have the Same Length?

No.

For example:

```text
A → 100 tokens
B → 2,000 tokens
C → 50 tokens
D → 10,000 tokens
```

They can coexist.

Their KV caches remain independent:

```text
KV_A
KV_B
KV_C
KV_D
```

Paged block allocation makes their different memory requirements easier to manage.

---

## 19.20 Batch Size vs Sequence Length

Do not confuse:

### Batch size

```text
How many requests/sequences are processed together?
```

with:

### Sequence length

```text
How many tokens does a particular request contain?
```

For example:

```text
Batch size = 8

A → 100 tokens
B → 500 tokens
C → 10,000 tokens
D → 2,000 tokens
...
```

Continuous batching allows the active batch to change dynamically while sequence lengths differ.

---

## 19.21 Full Inference-System Picture

```text
LLM inference
      ↓
Many requests
      ↓
Each request has a KV Cache
      ↓
KV Cache becomes large
      ↓
GQA/MQA reduce KV size
      ↓
Paged Attention manages KV memory
      ↓
Continuous Batching manages requests
      ↓
Scheduler decides what runs
      ↓
GPU stays highly utilized
```

Each technique solves a different problem.

---

## 19.22 Final Mental Model

Remember these pieces:

```text
GQA
↓
Reduce the amount of KV data


Paged Attention
↓
Manage that KV data efficiently in memory


Continuous Batching
↓
Dynamically keep useful requests in the active workload


Scheduler
↓
Decide which requests enter/leave and when
```

Together:

```text
Incoming Requests
       ↓
     Queue
       ↓
   Scheduler
       ↓
Continuous Batching
       ↓
   Active Requests
       ↓
   KV Caches
       ↓
Paged KV Blocks
       ↓
      GPU
```

The core idea:

> **Continuous batching keeps replacing completed requests with waiting requests so the GPU can keep processing useful work instead of waiting for an entire fixed batch to finish.**

---

## 19.23 Cross Questions

### Question 1

Suppose:

```text
GPU can handle 4 active requests.

Currently:
A B C D
```

A finishes and E is waiting.

Why isn't adding E simply a matter of changing:

```text
[A B C D]
```

to:

```text
[E B C D]
```

What computation and memory setup does E need before it can participate in decoding?

### Question 2

Suppose:

```text
A → 100 tokens
B → 5,000 tokens
C → 50 tokens
D → 10,000 tokens
```

Why doesn't the different sequence length prevent them from being processed together?

Think about the distinction between:

```text
Batch size
vs.
Sequence length
```

### Question 3

Why are Paged Attention and Continuous Batching complementary?

Think about:

```text
Request finishes
      ↓
KV blocks become free
      ↓
New request enters
```
