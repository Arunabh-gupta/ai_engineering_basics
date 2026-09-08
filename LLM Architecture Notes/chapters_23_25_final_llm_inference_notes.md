# Final Chapters — LLM Inference & Infrastructure

These chapters conclude the architecture/inference section and connect the individual concepts into one end-to-end mental model.

---

# Chapter 23 — GPU Parallelism in Practice

## 23.1 The Three Main Strategies

```text
Parallelism
├── Data Parallelism
├── Tensor Parallelism
└── Pipeline Parallelism
```

### Data Parallelism

The complete model is replicated on each GPU.

```text
GPU 1 → Full Model + Requests A/B
GPU 2 → Full Model + Requests C/D
GPU 3 → Full Model + Requests E/F
```

**Purpose:**

> Increase throughput by processing different requests on different GPUs.

Important limitation:

> Data parallelism does not make a model larger than one GPU's VRAM fit on that GPU.

---

### Tensor Parallelism

The computation inside a Transformer layer is split across GPUs.

For:

\[
Y=XW
\]

a large matrix can be partitioned:

```text
             W
     ┌───────┬───────┐
     │  W₁   │  W₂   │
     └───────┴───────┘
        GPU 1   GPU 2
```

Then:

```text
GPU 1 → X × W₁
GPU 2 → X × W₂
```

The partial results are combined as required.

**Purpose:**

> Allow multiple GPUs to cooperate on large computations within a layer.

---

### Pipeline Parallelism

The Transformer is split by layers.

```text
GPU 1 → Layers 1–10
GPU 2 → Layers 11–20
GPU 3 → Layers 21–30
GPU 4 → Layers 31–40
```

The hidden representation flows through the GPUs:

```text
Input
 ↓
GPU 1
 ↓
GPU 2
 ↓
GPU 3
 ↓
GPU 4
 ↓
Output
```

**Purpose:**

> Split the model itself across GPUs by assigning different layers to different GPUs.

---

## 23.2 Pipeline Bubbles

Pipeline parallelism can create periods where some GPUs are waiting.

```text
GPU 1 → WORK
GPU 2 → WAIT
GPU 3 → WAIT
GPU 4 → WAIT

GPU 1 → WAIT
GPU 2 → WORK
GPU 3 → WAIT
GPU 4 → WAIT
```

These idle periods are called **pipeline bubbles**.

Scheduling multiple pieces of work can reduce the amount of idle time.

---

## 23.3 GPU-to-GPU Communication

Model-parallel GPUs need to exchange tensors or intermediate results.

```text
GPU 1
  ↓
Hidden state
  ↓
GPU 2
```

Communication can use hardware interconnects such as:

```text
PCIe
NVLink
```

depending on the system.

The faster the GPU-to-GPU communication, the less time the GPUs may spend waiting for data.

---

## 23.4 Multiple GPUs Are Not Automatically One Big GPU

If:

```text
GPU 1 = 24 GB
GPU 2 = 24 GB
```

this does not normally become:

```text
One GPU = 48 GB
```

Each GPU has its own physical VRAM.

Software must explicitly distribute:

```text
Model data
Intermediate tensors
KV Cache
Computation
```

across the GPUs.

---

## 23.5 Combining Parallelism

Large systems can combine:

```text
Data Parallelism
+
Tensor Parallelism
+
Pipeline Parallelism
```

For example, multiple model-parallel groups can serve different requests.

The appropriate strategy depends on:

- model size
- GPU memory
- number of GPUs
- GPU interconnect
- throughput requirements
- latency requirements

---

## 23.6 Final Mental Model

```text
More independent requests
        ↓
Data Parallelism
        ↓
Replicate the model


Model doesn't fit on one GPU
        ↓
Model Parallelism
        │
        ├── Tensor Parallelism
        │      ↓
        │   Split computation
        │
        └── Pipeline Parallelism
               ↓
            Split layers
```

---

# Chapter 24 — Distributed LLM Inference

## 24.1 What Is Distributed Inference?

Distributed inference means using multiple GPUs or machines to execute a model or serve requests.

Conceptually:

```text
Inference Runtime
       ↓
 ┌─────┼─────┐
 ↓     ↓     ↓
GPU 1 GPU 2 GPU 3
```

The runtime coordinates the GPUs.

---

## 24.2 The New Bottleneck: Communication

When everything runs on one GPU:

```text
GPU
 ↓
Compute
 ↓
Compute
 ↓
Compute
```

With multiple GPUs:

```text
GPU 1 → Compute
        ↓
     Transfer
        ↓
GPU 2 → Compute
        ↓
     Transfer
        ↓
GPU 3
```

The GPUs now have to communicate.

Therefore:

> More GPUs do not automatically mean proportionally faster inference.

---

## 24.3 Computation vs Communication

Distributed performance depends on balancing:

```text
GPU computation
+
GPU memory
+
GPU-to-GPU bandwidth
+
Communication latency
+
Parallelism strategy
```

If communication becomes a major bottleneck, GPUs may spend time waiting rather than computing.

---

## 24.4 Distributed Inference and KV Cache

The KV Cache can also be distributed depending on the parallelism strategy.

For example, with pipeline parallelism:

```text
GPU 1
├── Layers 1–20
└── KV Cache for Layers 1–20

GPU 2
├── Layers 21–40
└── KV Cache for Layers 21–40
```

The exact layout varies with the implementation.

General principle:

> Data should be located where the computation that needs it is performed.

---

## 24.5 Distributed Inference vs Data Parallel Serving

These are different ideas.

### Data Parallel Serving

```text
GPU 1 → Model copy → Requests A/B
GPU 2 → Model copy → Requests C/D
```

The GPUs mostly work independently.

### Model-Parallel Inference

```text
GPU 1 → Part of model
GPU 2 → Part of model
```

The GPUs cooperate on the same model execution.

---

## 24.6 Final Mental Model

```text
Large Model
     ↓
Distribute across GPUs
     ↓
GPU 1 ↔ GPU 2 ↔ GPU 3
     ↓
Communication overhead
     ↓
Overall inference performance
```

The goal is to keep communication low enough that the extra GPUs provide useful additional capacity or compute.

---

# Chapter 25 — End-to-End LLM Inference

This chapter connects the entire architecture/inference section.

---

## 25.1 Step 1 — User Sends Text

```text
"Explain attention"
```

---

## 25.2 Step 2 — Tokenization

```text
Text
 ↓
Tokenizer
 ↓
Token IDs
```

The Transformer operates on numerical representations, not raw text.

---

## 25.3 Step 3 — Prefill

The entire prompt is processed through the Transformer.

Conceptually:

```text
Token IDs
 ↓
Embedding
 ↓
Transformer layers
 ↓
Q / K / V
 ↓
Attention
 ↓
FFN
 ↓
...
```

During prefill, the KV Cache is constructed.

---

## 25.4 Step 4 — First Generated Token

The final hidden representation is passed through the LM Head:

```text
Hidden representation
 ↓
LM Head
 ↓
Logits
 ↓
Probability distribution
```

The decoding system then applies strategies such as:

```text
Temperature
Top-K
Top-P
Sampling / Greedy decoding
```

and selects the next token.

---

## 25.5 Step 5 — Decode Loop

After the first generated token, decoding becomes iterative:

```text
New token
   ↓
Query
   ↓
Previously stored KV Cache
   ↓
Attention
   ↓
Transformer
   ↓
Logits
   ↓
Sampling / decoding
   ↓
Next token
   ↓
Repeat
```

The KV Cache avoids recomputing the keys and values of previous tokens at every decoding step.

---

## 25.6 Step 6 — Response

The generated token IDs are converted back into text:

```text
Token IDs
 ↓
Tokenizer decoding
 ↓
Text
 ↓
User
```

---

# 25.7 Where All the Optimizations Fit

```text
                    LLM
                     │
                Transformer
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
   Quantization     GQA       Parallelism
        ↓            ↓            ↓
 Smaller weights  Smaller KV   Multiple GPUs
                     │
                     ↓
              Paged Attention
                     │
                     ↓
            Efficient KV memory
                     │
                     ↓
            Continuous Batching
                     │
                     ↓
             Multiple requests
```

Each optimization solves a different problem.

### Quantization

```text
Reduces model-weight memory
```

### GQA / MQA

```text
Reduces KV-cache memory
```

### Paged Attention

```text
Manages KV-cache memory efficiently
```

### Continuous Batching

```text
Improves utilization across requests
```

### GPU Parallelism

```text
Allows larger models and/or higher throughput
```

---

# 25.8 Where Runtime, Kernels, and GPU Fit

Underneath the entire inference process:

```text
Inference Runtime
        ↓
      Kernels
        ↓
       GPU
```

The responsibilities are:

```text
Transformer
→ What computation is required?

Inference Runtime
→ When/how should it be executed?

Kernel
→ How should the GPU perform the operation?

GPU
→ Actually execute the instructions
```

This is the core hardware/software relationship from Chapter 21.

---

# 25.9 The Complete Request Journey

```text
                         USER
                           ↓
                          Text
                           ↓
                       Tokenizer
                           ↓
                        Token IDs
                           ↓
                        PREFILL
                           ↓
                      Transformer
                           ↓
                    KV Cache created
                           ↓
                       LM Head
                           ↓
                         Logits
                           ↓
                  Sampling / Decoding
                           ↓
                     First token
                           ↓
                         DECODE
                           ↓
                  Query + KV Cache
                           ↓
                      Transformer
                           ↓
                         Logits
                           ↓
                  Sampling / Decoding
                           ↓
                         Token
                           ↓
                       Repeat...
                           ↓
                        Response
```

Underneath:

```text
Inference Runtime
        ↓
   Scheduling
   Memory management
   Batching
   KV-cache management
        ↓
      Kernels
        ↓
       GPU
```

And when multiple GPUs are required:

```text
          ┌─────────┐
          │ Runtime │
          └────┬────┘
               ↓
      Parallelism strategy
         ┌─────┼─────┐
         ↓     ↓     ↓
       GPU 1 GPU 2 GPU 3
         ↕     ↕     ↕
        GPU-to-GPU communication
```

---

# 25.10 The Complete Mental Model

You can now understand an LLM at five levels.

### 1. Architecture

```text
Transformer
```

Answers:

> What does the model calculate?

### 2. Generation

```text
Prefill
+
Decode
+
Sampling
```

Answers:

> How does the model generate text?

### 3. Memory

```text
Weights
+
KV Cache
+
Activations
```

Answers:

> What data needs to be stored?

### 4. Optimization

```text
Quantization
GQA
Paged Attention
Continuous Batching
```

Answers:

> How do we make inference more efficient?

### 5. Infrastructure

```text
Runtime
+
Kernels
+
GPU
+
Multi-GPU Parallelism
```

Answers:

> How do we actually execute and serve the model efficiently?

---

# Final Architecture → Inference Map

```text
                    LLM APPLICATION
                          │
                          ↓
                        Prompt
                          │
                          ↓
                      Tokenizer
                          │
                          ↓
                    Token IDs
                          │
                          ↓
                    ┌───────────┐
                    │ PREFILL   │
                    └─────┬─────┘
                          ↓
                    Transformer
                          │
              ┌───────────┴───────────┐
              ↓                       ↓
          Model Weights             KV Cache
              ↓                       ↓
         Quantization                 GQA
                                      ↓
                              Paged Attention
              └───────────┬───────────┘
                          ↓
                     LM Head
                          ↓
                       Logits
                          ↓
                  Sampling / Decode
                          ↓
                     New Token
                          ↓
                    ┌───────────┐
                    │  DECODE   │
                    └─────┬─────┘
                          ↓
                  Query + KV Cache
                          ↓
                     Transformer
                          ↓
                       Logits
                          ↓
                       Repeat
                          ↓
                       Output
```

The execution infrastructure underneath it is:

```text
                 Inference Runtime
                        │
          ┌─────────────┼─────────────┐
          ↓             ↓             ↓
      Scheduler      Memory        Model
                     Manager       Manager
          │             │
          └─────────────┼─────────────┘
                        ↓
                      Kernels
                        ↓
                       GPU
                        │
               ┌────────┴────────┐
               ↓                 ↓
            GPU 1 ↔ GPU 2 ↔ GPU 3
```

## Final Takeaway

> **The Transformer defines the computation. The inference runtime orchestrates it. Kernels implement the individual operations efficiently. GPUs perform those operations. Quantization, GQA, Paged Attention, Continuous Batching, and GPU parallelism make the overall system more memory-efficient, faster, or more scalable.**

This completes the **core LLM architecture and inference foundation**.

The next phase is no longer primarily about understanding how the Transformer works internally.

It is about **building with these models**:
- model APIs
- prompting
- structured outputs
- embeddings
- RAG
- vector databases
- tool calling
- agents
- evaluation
- and eventually complete AI applications.
