# Chapter 21 — Model Loading & Inference Engines

## Core Idea

The four components operate at different levels:

```text
Transformer
    ↓
"What computation is required?"
    ↓
Inference Runtime
    ↓
"When/how should it be executed?"
    ↓
Kernel
    ↓
"How should the GPU perform this operation?"
    ↓
GPU
    ↓
"Actually execute the instructions"
```

## 1. Transformer

The Transformer defines the **mathematical architecture**:

```text
Embedding
↓
Attention
↓
FFN
↓
Normalization / Residuals
↓
...
↓
LM Head
```

It specifies what computations are required, but does not inherently care whether they run on a CPU, GPU, or another accelerator.

## 2. Inference Runtime / Engine

The runtime is the **orchestrator**.

It handles things such as:

- Loading model weights
- Allocating memory
- KV-cache management
- Scheduling requests
- Continuous batching
- Choosing/launching appropriate operations and kernels
- Managing inference execution

It answers:

> **How and when should the model computation be executed?**

## 3. GPU Kernel

A kernel is code designed to execute a particular operation on the GPU.

Examples:

```text
Matrix multiplication kernel
Attention kernel
Softmax kernel
Normalization kernel
Quantized GEMM kernel
```

Conceptually:

```text
Runtime
   ↓
Launch kernel
   ↓
GPU executes kernel
```

The kernel provides the low-level implementation of the mathematical operation.

## 4. GPU

The GPU is the **hardware** that actually executes the kernel instructions.

It performs the huge number of numerical operations required by the model and provides GPU memory/VRAM for things such as:

```text
Model weights
KV Cache
Activations
Temporary/runtime buffers
```

## Example: Attention

The Transformer requires:

\[
Attention(Q,K,V)
=
softmax\left(rac{QK^T}{\sqrt{d_k}}ight)V
\]

The runtime organizes the computation and launches suitable kernels.

```text
Transformer
  ↓
"Calculate attention"
  ↓
Runtime
  ↓
Launch attention kernel
  ↓
GPU executes kernel
  ↓
Attention output
```

Modern systems can fuse several operations into one optimized kernel.

## Example: Quantized Weights

The Transformer still conceptually needs:

\[
Y=XW
\]

If \(W\) is quantized:

```text
Quantized weights
+
Activations
↓
Quantized kernel
↓
GPU
```

The kernel knows how to interpret the quantized representation and its scales/metadata.

## Model Loading

A model on the SSD is not yet a running model.

Simplified flow:

```text
SSD
 ↓
Read model/configuration
 ↓
Load/interpret weights
 ↓
Allocate memory
 ↓
Move weights to GPU VRAM
 ↓
Initialize runtime
 ↓
Ready for inference
```

Loading and inference are separate phases.

```text
Loading:
SSD → memory → GPU VRAM

Inference:
Prompt → Transformer operations → GPU → generated tokens
```

Servers normally keep the loaded model in GPU memory rather than loading it again for every request.

## Paged Attention and Continuous Batching

These are primarily **inference-system optimizations**, not changes to the fundamental Transformer architecture.

```text
Paged Attention
→ runtime manages KV-cache blocks
→ specialized kernels access them efficiently

Continuous Batching
→ runtime/scheduler manages active requests
```

## Quantization

Quantization primarily reduces:

```text
Model-weight memory
```

GQA/MQA primarily reduce:

```text
KV-cache memory
```

Paged Attention manages:

```text
KV-cache allocation
```

Continuous Batching manages:

```text
Active requests
```

## The Complete Stack

```text
Application
      ↓
Inference Runtime
      ↓
Transformer computation
      ↓
GPU Kernels
      ↓
GPU
```

Or, by responsibility:

```text
Transformer → What computation?
Runtime     → When/how to execute?
Kernel      → How to implement it on GPU?
GPU         → Actually execute it
```

## Cross Question

For:

\[
Y=XW
\]

map each responsibility:

```text
Defining that Y = XW is required → Transformer
Deciding when to execute it       → Runtime
Providing optimized GPU code      → Kernel
Physically performing the math    → GPU
```

> **The Transformer defines what needs to be calculated, the runtime orchestrates execution, kernels implement the operations for the GPU, and the GPU performs the actual computation.**
