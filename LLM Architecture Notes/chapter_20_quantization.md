# Chapter 20 — Quantization

## 20.1 What Is Quantization?

A Transformer contains millions or billions of learned parameters called **model weights**.

Quantization means representing these numerical values using **fewer bits**.

```text
High precision
      ↓
Lower precision
      ↓
Fewer bits
      ↓
Less memory
```

The fundamental tradeoff is:

```text
Less memory
      ↕
Less numerical precision
```

> Quantization reduces the numerical precision used to represent parameters, not the number of parameters.

## 20.2 Bits and Memory

A bit can represent 0 or 1. In general:

\[
2^n
\]

possible values can be represented with \(n\) bits.

Useful rough memory estimates:

```text
FP32 → 4 bytes/parameter
FP16 → 2 bytes/parameter
INT8 → 1 byte/parameter
INT4 → 0.5 bytes/parameter
```

Therefore, for 1B parameters:

```text
FP32 → ~4 GB
FP16 → ~2 GB
INT8 → ~1 GB
INT4 → ~0.5 GB
```

These are raw-weight estimates; real models require additional metadata and runtime memory.

## 20.3 Example: 70B Model

```text
70B parameters

FP32 → ~280 GB
FP16 → ~140 GB
INT8 → ~70 GB
INT4 → ~35 GB
```

The parameter count has not changed. Only the representation has.

## 20.4 Why Can Lower Precision Work?

A neural network can often tolerate some numerical approximation.

For example:

```text
Original:
0.73284

Approximation:
0.73
```

The difference is quantization error.

If the accumulated error remains acceptable, the memory savings can be much more valuable than the lost numerical precision.

## 20.5 Duplicate Quantized Values Are Expected

Different original weights can map to the same quantized level:

```text
0.73284 ─┐
         ├──→ same quantized level
0.73285 ─┘
```

This is not something the Transformer or GPU needs to fix.

It is an intentional consequence of having fewer representable numerical levels.

> Different original weights mapping to the same quantized value is an expected part of quantization.

## 20.6 We Usually Don't Literally Store 0.73

The simplified explanation:

```text
0.73284 → 0.73
```

is useful for intuition, but practical INT8/INT4 quantization normally stores compact integer-like **codes** together with quantization metadata.

Conceptually:

```text
Original floating-point values
        ↓
Quantization
        ↓
Quantized codes + scales/metadata
```

For example, a quantized representation might store an integer code such as `93` together with a scale that tells the system how to interpret it.

## 20.7 Scale and Zero-Point

A **scale** maps the quantized representation back toward the original numerical range.

Conceptually:

```text
Original range
-2.0 ---------------- +2.0
          ↓
        scale
          ↓
Quantized range
-128 ---------------- +127
```

A common affine relationship is:

\[
x pprox scale 	imes (q-zero\_point)
\]

where \(x\) is the original value and \(q\) is the quantized value.

The exact implementation varies by quantization method.

## 20.8 Symmetric vs Asymmetric Quantization

### Symmetric

```text
-maximum ← 0 → +maximum
```

The range is centered around zero.

### Asymmetric

```text
minimum ←────────────→ maximum
```

The range can be shifted, with a zero-point representing the offset.

## 20.9 Per-Tensor vs Per-Channel Quantization

### Per-tensor

One scale is used for an entire tensor:

```text
Entire tensor
     ↓
One scale
```

### Per-channel

Different channels use different scales:

```text
Channel 1 → scale 1
Channel 2 → scale 2
Channel 3 → scale 3
...
```

More local scales can improve accuracy for varying value distributions, at the cost of additional metadata.

## 20.10 Weight Quantization

**Weight-only quantization** means:

```text
Weights → INT4 / INT8
Activations → FP16 / BF16
```

This can greatly reduce model-weight memory while leaving much of the computation at higher precision.

## 20.11 Activation Quantization

Weights are not the only numerical values.

During inference, intermediate values called **activations** are also produced.

Therefore:

```text
Weight quantization
→ quantize model parameters

Activation quantization
→ quantize intermediate values
```

Activation quantization is generally more challenging because activation distributions can vary with the input.

## 20.12 Does Quantization Make Inference Faster?

Potentially, yes — but not automatically.

Two possible benefits are:

```text
Smaller representation
      ↓
Less data movement
      ↓
Potentially faster
```

and:

```text
Lower precision
      ↓
Potentially more efficient hardware operations
      ↓
Potentially faster
```

But:

```text
4-bit ≠ automatically 4× faster
```

The actual speed depends on:

- GPU hardware
- quantization format
- kernels
- inference engine
- whether the workload is compute- or memory-bound

Remember:

```text
4× fewer bits
        ≠
4× less computation
        ≠
4× faster inference
```

## 20.13 Who Handles Quantized Weights?

This was an important cross question.

### Transformer architecture

Defines **what computation should happen**:

```text
Attention
FFN
Residuals
Normalization
...
```

The Transformer itself does not need to manage whether weights are FP16 or INT4.

### Quantization algorithm

Defines:

```text
How should the original values be represented
using fewer bits while keeping error acceptable?
```

The quantization process creates the quantized representation.

### Inference runtime

Handles things such as:

```text
Loading the quantized model
Scheduling operations
Managing execution
```

### Kernel

The low-level GPU code knows how to:

1. load quantized values
2. interpret their representation
3. apply scales/metadata
4. perform the required arithmetic
5. produce the output in the required precision

### GPU

The GPU executes those kernels.

The responsibility chain is:

```text
Transformer
   ↓
defines computation

Quantization
   ↓
defines numerical representation

Runtime
   ↓
loads + orchestrates

Kernel
   ↓
implements low-level computation

GPU
   ↓
executes kernel
```

## 20.14 Quantization vs KV Cache

These solve different memory problems.

### Quantization

```text
Bits per model parameter ↓
        ↓
Model-weight memory ↓
```

### GQA

```text
Number of independent KV heads ↓
        ↓
KV-cache memory ↓
```

Therefore:

```text
Quantization
→ smaller model-weight memory

GQA
→ smaller KV-cache memory
```

Together:

```text
Smaller weights
+
Smaller KV Cache
=
Lower VRAM requirement
```

## 20.15 Example: Quantization and GPU VRAM

Suppose:

```text
GPU VRAM = 24 GB
Model weights = 16 GB
KV Cache = 6 GB
Other = 2 GB
```

Then:

```text
16 + 6 + 2 = 24 GB
```

The GPU is essentially full.

If quantization reduces the weights:

```text
16 GB → 8 GB
```

roughly 8 GB of VRAM becomes available.

That extra space could potentially support:

- a larger KV Cache
- longer context
- more concurrent requests
- a larger active batch

## 20.16 Model Size vs VRAM Requirement

If someone says:

> "This is a 70B model."

that tells us only:

```text
70 billion parameters
```

The complete inference-memory requirement also depends on:

```text
Precision / quantization
+
KV Cache
+
Context length
+
Batch size
+
Runtime overhead
```

For example:

```text
70B @ FP16
→ ~140 GB raw weights

70B @ 4-bit
→ ~35 GB raw weights
```

Actual inference memory is higher because of metadata, KV Cache, activations, and runtime overhead.

## 20.17 Full GPU Memory Picture

```text
                    GPU VRAM
┌────────────────────────────────────────┐
│ Model Weights                          │
│ ↓ Quantization reduces this            │
├────────────────────────────────────────┤
│ KV Cache                               │
│ ↓ GQA/MQA reduce this                  │
│ ↓ Paged Attention manages this         │
├────────────────────────────────────────┤
│ Activations                            │
├────────────────────────────────────────┤
│ Temporary / Runtime Memory             │
└────────────────────────────────────────┘
```

## 20.18 Optimization Stack

```text
Model has billions of parameters
             ↓
       Model weights
             ↓
       Quantization
             ↓
   Reduce weight memory

Generated tokens create KV Cache
             ↓
          MQA/GQA
             ↓
   Reduce KV-cache memory

Many requests have dynamic caches
             ↓
     Paged Attention
             ↓
   Manage GPU memory efficiently

Requests finish at different times
             ↓
    Continuous Batching
             ↓
   Keep GPU utilization high
```

Each optimization attacks a different bottleneck.

## 20.19 Final Mental Model

> **Quantization reduces the numerical precision used to represent model values, allowing the same model parameters to occupy substantially less memory.**

Core tradeoff:

```text
Fewer bits
    ↓
Less memory
    ↓
Less data movement
    ↓
Potentially faster / cheaper inference

BUT

Fewer bits
    ↓
More approximation
    ↓
Potential quality loss
```

Rough calculation:

\[
	ext{Weight Memory}
pprox
	ext{Number of Parameters}
	imes
	ext{Bytes per Parameter}
\]

## 20.20 Cross Questions

### Question 1

A model has 6.5B parameters. Approximately how much raw memory would its weights require in FP32, FP16, INT8, and INT4?

### Question 2

Suppose:

```text
GPU VRAM = 24 GB
Model weights = 18 GB
KV Cache = 4 GB
Other memory = 2 GB
```

What happens if the weights are quantized from 16-bit to 8-bit, assuming the weight memory roughly halves?

### Question 3

Why are these statements different?

```text
"Quantization reduces the model from 16B parameters to 4B parameters."

vs.

"Quantization represents the same 16B parameters using fewer bits."
```

### Question 4

If GQA and quantization both reduce memory, what exactly is each one reducing?

```text
Quantization → ?
GQA → ?
```

### Question 5

Why doesn't 4-bit quantization automatically mean the model is 4× faster?

Think about:

```text
Memory
vs.
Computation
vs.
Hardware / kernels
```

### Cross Question 6

Suppose two original weights are:

```text
0.73284
0.73285
```

and both map to the same quantized level.

Who handles this mapping?

Think about:

```text
Transformer architecture
Quantization algorithm
Inference runtime
Kernel
GPU
```

The key idea is that duplicate quantized values are intentional. The quantization algorithm creates the representation, while the runtime and kernels know how to use that representation during inference.
