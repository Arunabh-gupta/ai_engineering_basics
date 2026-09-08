# Chapter 22 — Model & GPU Parallelism

## Core Problem

A model may be too large for a single GPU.

```text
Model = 70B parameters
GPU = 24 GB VRAM
```

Multiple GPUs can distribute either the **workload** or the **model**.

---

## 22.1 Data Parallelism

The complete model is replicated on every GPU.

```text
GPU 1 → Full Model + Request A
GPU 2 → Full Model + Request B
GPU 3 → Full Model + Request C
GPU 4 → Full Model + Request D
```

Useful for:

- serving more independent requests
- increasing throughput

Important limitation:

> Data parallelism does not make a model larger than one GPU's VRAM fit on that GPU.

If the model is 40 GB and each GPU is 24 GB:

```text
GPU 1 → 40 GB ❌
GPU 2 → 40 GB ❌
```

Adding GPUs does not automatically combine their VRAM into one pool.

---

## 22.2 Model Parallelism

The model itself is split across GPUs.

```text
GPU 1 → Part of model
GPU 2 → Another part
GPU 3 → Another part
```

This can allow a model larger than one GPU's VRAM to run across multiple GPUs.

Two major forms:

```text
Model Parallelism
       │
       ├── Pipeline Parallelism
       └── Tensor Parallelism
```

---

## 22.3 Pipeline Parallelism

The Transformer is split **by layers**.

Example:

```text
GPU 1 → Layers 1–10
GPU 2 → Layers 11–20
GPU 3 → Layers 21–30
GPU 4 → Layers 31–40
```

Data flows through the GPUs:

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

Each GPU stores only its assigned layers.

### Pipeline Bubble

Because the stages depend on one another, some GPUs can be idle:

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

Scheduling multiple pieces of work can reduce the bubbles.

---

## 22.4 Tensor Parallelism

Tensor parallelism splits the **computation inside a layer**.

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

If:

\[
W=[W_1\ W_2]
\]

then:

\[
XW=[XW_1\ XW_2]
\]

So:

```text
GPU 1:
X × W₁ → Y₁

GPU 2:
X × W₂ → Y₂
```

The partial results are combined as required by the particular partitioning scheme.

Key idea:

> Multiple GPUs cooperate on the same layer's computation.

---

## 22.5 Pipeline vs Tensor Parallelism

### Pipeline Parallelism

Splits:

```text
Transformer layers
```

Example:

```text
GPU 1 → Layers 1–20
GPU 2 → Layers 21–40
```

### Tensor Parallelism

Splits:

```text
Large tensors / computations within layers
```

Mental shortcut:

```text
Pipeline:
"GPU 1 handles these layers;
 GPU 2 handles those layers."

Tensor:
"GPU 1 and GPU 2 cooperate
inside the same layer."
```

---

## 22.6 GPU-to-GPU Communication

Model-parallel GPUs need to exchange data.

For example:

```text
GPU 1
   ↓
Hidden state
   ↓
GPU 2
```

or:

```text
GPU 1 ─────┐
           ├── communication / synchronization
GPU 2 ─────┘
```

Depending on the hardware, communication can use interconnects such as:

```text
PCIe
NVLink
```

Faster GPU-to-GPU communication can make model-parallel execution more efficient.

---

## 22.7 Why Multiple GPUs Are Not Automatically One Big GPU

Suppose:

```text
GPU 1 = 24 GB VRAM
GPU 2 = 24 GB VRAM
```

This does not normally become:

```text
One GPU = 48 GB VRAM
```

Each GPU has its own physical VRAM.

```text
GPU 1 → 24 GB
GPU 2 → 24 GB
```

Software must explicitly distribute data and computation between them.

---

## 22.8 Model Parallelism and KV Cache

The KV Cache exists at every Transformer layer.

With pipeline parallelism:

```text
GPU 1
├── Layers 1–20
└── KV Cache for Layers 1–20

GPU 2
├── Layers 21–40
└── KV Cache for Layers 21–40
```

So the KV Cache can be distributed alongside the model layers.

For tensor parallelism, the exact KV-cache layout depends on the implementation.

General principle:

> When computation is distributed, associated model and intermediate data must be placed where the computation needs them.

---

## 22.9 Data Parallelism vs Model Parallelism

| | Data Parallelism | Model Parallelism |
|---|---|---|
| Model | Replicated | Partitioned |
| Main purpose | More throughput | Run larger models |
| Full model on each GPU? | Yes | No |
| Solves model-too-large-for-one-GPU? | No | Yes |
| Main examples | Independent requests | Tensor / Pipeline |

---

## 22.10 Combining Parallelism

Large systems can combine:

```text
Data Parallelism
+
Tensor Parallelism
+
Pipeline Parallelism
```

For example, multiple model-parallel groups can serve different requests:

```text
Model Group A
→ Tensor + Pipeline Parallelism

Model Group B
→ Tensor + Pipeline Parallelism
```

The exact configuration depends on:

- model size
- GPU memory
- number of GPUs
- GPU interconnect
- desired throughput
- latency requirements

---

## 22.11 Inference vs Training

These techniques are used in both training and inference.

For inference, major concerns are:

```text
Can the model fit?
Can we generate tokens quickly?
Can we serve enough requests?
```

Training additionally requires:

```text
Forward pass
+
Backward pass
+
Gradients
+
Optimizer states
```

Therefore training generally has substantially greater memory and communication requirements.

---

## 22.12 Practical Example

Suppose:

```text
70B model
4-bit raw weights ≈ 35 GB

GPU 1 = 24 GB
GPU 2 = 24 GB
```

The model cannot fit on one GPU.

A model-parallel strategy can distribute it:

```text
GPU 1 → part of model
GPU 2 → remaining part
```

Each GPU then holds part of the model plus its required runtime/intermediate data and, depending on the parallelism strategy, part of the KV Cache.

The GPUs cooperate to execute what is logically one model.

---

## 22.13 Final Mental Model

```text
                Multiple GPUs
                     │
          ┌──────────┴──────────┐
          ↓                     ↓
   More independent       Bigger model
       requests
          ↓                     ↓
 Data Parallelism        Model Parallelism
                                │
                       ┌────────┴────────┐
                       ↓                 ↓
                   Pipeline           Tensor
                   Parallelism        Parallelism
                       ↓                 ↓
                  Split layers     Split computation
```

Ask:

> **Do I need more capacity for independent requests?**

→ Data Parallelism

> **Does the model itself not fit on one GPU?**

→ Model Parallelism

Then:

```text
Pipeline Parallelism
→ split by layers

Tensor Parallelism
→ split computations/tensors within layers
```

Most important takeaway:

> **Multiple GPUs do not automatically behave like one giant GPU with combined VRAM. The inference system must explicitly partition the model/workload and coordinate communication between GPUs.**
