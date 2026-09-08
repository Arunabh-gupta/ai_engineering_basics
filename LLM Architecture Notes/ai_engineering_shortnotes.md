# AI Engineering Shortnotes

## Course Goal

Become an AI Engineer who can build production-ready LLM applications using strong backend engineering practices.

The focus is not machine learning research. The focus is:

- using existing models well
- designing reliable AI-backed systems
- handling cost, latency, safety, and evaluation
- integrating LLMs into backend services

## Lesson 1: What Is AI?

### Core Idea

Traditional backend software usually follows explicit rules:

```text
input -> deterministic code -> output
```

AI systems use learned behavior:

```text
input -> statistical model -> probable output
```

AI is useful when the input space is large, messy, ambiguous, or hard to fully encode with manual rules.

### Backend Comparison

In backend engineering, business logic is usually deterministic:

- same valid input
- same code path
- same expected output

In AI systems, outputs are probabilistic:

- answers can vary
- confidence may be uncertain
- the model can be wrong while sounding confident

Production AI engineering is about wrapping probabilistic model behavior with deterministic backend safeguards.

### Good AI Use Cases

- support ticket classification
- summarization
- document Q&A
- field extraction from messy text
- natural language to SQL
- code review assistance
- response drafting

### Poor AI Use Cases

- calculating taxes
- enforcing permissions
- directly approving refunds
- performing irreversible actions without validation
- any workflow requiring exact correctness without checks

### Production Mindset

AI should often assist decisions, not blindly own critical business logic.

Prefer:

```text
LLM suggests -> backend validates -> human/rules approve -> system acts
```

Avoid:

```text
LLM decides -> system directly performs critical action
```

### Trade-Offs

AI gives flexibility and language understanding, but introduces:

- non-determinism
- latency
- per-request cost
- hallucinations
- harder testing
- harder debugging
- security risks

### Key Takeaway

An AI model is best treated like an intelligent but unreliable service dependency. The backend system must still own validation, authorization, persistence, observability, and failure handling.

### Confidence Thresholds

For classification-like tasks, confidence can be used to decide the next system action.

Example:

```text
high confidence -> auto-route
low confidence -> manual review
```

The threshold is a product and risk decision, not just a coding decision.

For example:

- low-risk ticket tagging may allow lower confidence
- refunds, compliance, or account changes require much higher confidence and extra validation

In production systems, confidence should usually be combined with:

- business rules
- user impact
- audit logs
- human review paths
- evaluation data from real examples

### Exercise

Extend a rule-based support ticket classifier with:

- a `technical_issue` category
- several technical keywords
- multiple test examples

Extension:

- return both `category` and `confidence`
- calculate confidence from matched keywords

## Lesson 2: Machine Learning vs Deep Learning vs Generative AI

### Why These Terms Exist

The AI field has layers of abstraction:

```text
AI -> Machine Learning -> Deep Learning -> Generative AI / LLMs
```

Each layer exists because engineers wanted systems to solve more complex problems with less hand-written logic.

### Artificial Intelligence

AI is the broad goal: build systems that perform tasks that normally require human-like judgment.

Examples:

- classify support tickets
- answer questions
- recommend products
- summarize documents

### Machine Learning

Machine Learning is a way to build AI by learning patterns from data instead of writing every rule manually.

Backend analogy:

```text
Traditional backend:
developer writes rules

Machine learning:
developer provides examples, model learns patterns
```

### Deep Learning

Deep Learning is a kind of machine learning that uses large neural networks to learn more complex patterns.

It became especially useful for:

- images
- speech
- language
- translation
- summarization

### Generative AI

Generative AI creates new content instead of only classifying or predicting labels.

Examples:

- text generation
- code generation
- image generation
- audio generation

LLMs are generative AI models specialized in language-like token prediction.

### Production Difference

Classic ML often returns labels, scores, or predictions:

```json
{"category": "billing", "confidence": 0.91}
```

Generative AI often returns open-ended text or structured content:

```json
{"reply": "I can help with your billing issue..."}
```

Generative outputs are more flexible, but harder to validate.

### Key Takeaway

Machine learning predicts from learned patterns. Deep learning uses large neural networks for richer pattern learning. Generative AI creates new outputs, which makes it powerful but more difficult to control in production.

## Lesson 3: Transformers

### Why Transformers Exist

Language depends heavily on context.

Older approaches struggled to connect words that were far apart in a sentence or document. Transformers were designed to process many tokens together and decide which parts of the input matter most for each output.

### Backend Analogy

A transformer is like a request handler that can inspect the whole request payload before deciding what each field means.

Example:

```text
"The user cannot access the account because the password reset link expired."
```

The word `expired` matters because of `password reset link`, not because it is meaningful alone.

### Core Idea

Transformers use attention to let each token look at other tokens and decide what is relevant.

Simplified:

```text
tokens -> embeddings -> attention layers -> output prediction
```

### Why This Matters For LLMs

Modern LLMs are mostly built with transformer architecture.

Transformers made it practical to train large models that can:

- summarize text
- answer questions
- generate code
- follow instructions
- use context from long prompts

### Production Takeaway

When using LLMs, the model does not understand your application like your backend does. It only sees the tokens placed in its context window.

Prompt design, retrieval, tool calling, and memory are all ways of deciding what context the transformer sees.

### Engineering Trade-Offs

Transformers are powerful, but:

- longer context costs more
- longer context can increase latency
- irrelevant context can reduce answer quality
- models can still miss or misuse important details

### Key Takeaway

Transformers are the architecture behind most modern LLMs. Their superpower is attention: connecting relevant pieces of context so the model can predict useful outputs.
