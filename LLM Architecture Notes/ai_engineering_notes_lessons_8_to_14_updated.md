# AI Engineering Notes — Lessons 8–13

## Lesson 8 — Softmax

### Why Softmax?
Attention first produces raw scores/logits from Query–Key dot products.

Example:
```text
The        -1.2
Bank        2.3
Approved    0.8
My         -0.4
Loan        3.5
```

These are **not probabilities**:
- They can be negative.
- They do not sum to 1.

Softmax converts the raw scores into a probability distribution.

```text
Raw Attention Scores
        ↓
      Softmax
        ↓
Attention Probabilities
```

### Formula
```text
softmax(xᵢ) = exp(xᵢ) / Σ exp(xⱼ)
```

Example:
```text
Scores:  [2, 5, 7]
Softmax: [0.006, 0.118, 0.876]  approximately
```

Properties:
- Every output is between 0 and 1.
- Outputs sum to 1.
- Larger scores receive larger probabilities.

### Numerical Stability
Large scores can make `exp(score)` overflow.

Use:
```python
max_score = max(scores)
exp_scores = [math.exp(score - max_score) for score in scores]
```

Then divide each exponential by their sum.

Subtracting the same constant from every score does **not** change the final Softmax distribution because the common factor cancels during normalization. It is done for numerical stability.

### Important
Softmax does **not** convert embeddings into probabilities.

It converts:
```text
raw scores / logits → probability distribution
```

---

## Lesson 9 — Multi-Head Attention

### Why Multiple Heads?
A sentence can contain multiple relationships at the same time.

Example:
```text
The bank approved my loan yesterday.
```

Possible relationships:
- `bank ↔ loan`
- `approved ↔ loan`
- `approved ↔ yesterday`
- grammatical relationships

One attention head produces one attention distribution. Multiple heads allow the model to learn different relationships from the same hidden representations.

### Each Head
Every head has its own learned projections:
```text
Wq₁, Wk₁, Wv₁
Wq₂, Wk₂, Wv₂
...
```

The same hidden representation is projected differently for each head.

### The Transformer Does NOT Choose One Head
All heads contribute.

```text
Head 1 ─┐
Head 2 ─┤
Head 3 ─┤ → Concatenate → Output Projection (Wo)
...     ─┘
```

The output projection learns how to mix information from the different heads.

### Important Distinction
A head has:
1. Attention probabilities — which tokens it attends to.
2. Head output — the vector produced from its weighted Values.

"Weighting a head's contribution" generally means weighting/mixing its output, not modifying its internal attention probabilities.

---

## Lesson 10 — From Contextual Representations to Generation

### 10.1 From Transformer Blocks to Generation

After passing through all transformer blocks, every token has a final hidden representation.

For:

```text
The bank approved my
```

we have:

```text
H(The)
H(bank)
H(approved)
H(my)
```

These are also called:

- Hidden states
- Hidden representations
- Contextual representations

They are **not** the original embedding vectors.

The embedding is the initial learned representation retrieved from the embedding matrix.

The hidden state is what that representation has become after being processed by the transformer and influenced by context.

Conceptually:

```text
Token ID
   ↓
Embedding
   ↓
Transformer Blocks
   ↓
Contextual Hidden Representation
```

---

### 10.2 Embedding vs Hidden Representation

Consider the token:

```text
bank
```

The embedding lookup for `bank` starts from the same learned vector regardless of the sentence.

But compare:

```text
The bank approved my loan.
```

with:

```text
The fisherman sat near the bank.
```

The surrounding context is different.

After transformer processing, the representation of `bank` can therefore be different in the two contexts.

Conceptually:

```text
Embedding(bank)
      ↓
Transformer processing
      ↓
H(bank | financial context)
```

versus:

```text
Embedding(bank)
      ↓
Transformer processing
      ↓
H(bank | river context)
```

This is why the final hidden representations are called **contextual representations**.

The important distinction is:

```text
Embedding
→ general learned representation of the token

Hidden State
→ context-dependent representation produced by the transformer
```

---

### 10.3 What Does a Final Hidden State Actually Contain?

Suppose:

```text
The bank approved my
```

After the final transformer block:

```text
H(The)
H(bank)
H(approved)
H(my)
```

Each hidden state is a high-dimensional vector.

For example, conceptually:

```text
H(my) = [0.31, -0.82, 0.17, 1.04, ...]
```

A real model may have thousands of dimensions.

The hidden state is **not**:

- a word
- a token ID
- a probability distribution
- the final answer itself

Instead, it is a learned representation containing information useful for predicting what should come next.

A good mental model is:

> The hidden state is the model's current internal representation of the sequence at that position.

---

### 10.4 Why Does the LM Head Use the Last Token's Hidden Representation?

This was one of the main cross questions.

Suppose our sequence is:

```text
The bank approved my
```

After the transformer:

```text
H(The)
H(bank)
H(approved)
H(my)
```

We want to answer:

> What token should come after `my`?

Therefore, we need the representation corresponding to the current final position:

```text
H(my)
```

Then:

```text
H(my)
  ↓
LM Head
  ↓
Vocabulary Logits
```

#### Important clarification

The LM Head does **not** inherently "look for the last token."

It is more accurate to think of it as a function that can be applied to a hidden state at any position:

```text
LM_Head(H) → vocabulary logits
```

The reason we use the last position during generation is that the last position is the **current prediction position**.

Each position predicts the token immediately after itself.

Conceptually:

```text
H(The)       → predict bank
H(bank)      → predict approved
H(approved)  → predict my
H(my)        → predict loan
```

Therefore:

```text
The bank approved my
                  ↑
          current prediction position
```

After generating `loan`:

```text
The bank approved my loan
                       ↑
                new prediction position
```

The prediction position moves to the right as generation continues.

---

### 10.5 Why Can't We Use H(approved) to Predict "loan"?

This was an important follow-up question.

It is tempting to think:

> `H(approved)` already knows about the sentence, so why can't it predict `loan`?

Because the prediction associated with `H(approved)` is the token immediately after `approved`.

Therefore:

```text
H(approved)
      ↓
predict "my"
```

not:

```text
predict "loan"
```

Because of causal masking, the position for `approved` cannot see future tokens such as `my` or `loan`.

The position for `my` is the one that has access to:

```text
The
bank
approved
my
```

and therefore can predict:

```text
loan
```

This gives the important alignment:

```text
Hidden state at position i
          ↓
predict token at position i + 1
```

---

### 10.6 Training vs Generation

This distinction explains why we talk about the "last hidden state" during generation.

#### During training

Suppose the training sequence is:

```text
The bank approved my loan
```

Causal masking lets us make all of these predictions while processing the sequence:

```text
H(The)       → bank
H(bank)      → approved
H(approved)  → my
H(my)        → loan
```

These predictions can be computed in parallel.

#### During generation

We do not know the future.

We start with:

```text
The bank approved my
```

and need to predict:

```text
loan
```

After selecting `loan`, the sequence becomes:

```text
The bank approved my loan
```

Then we predict the next token.

So:

```text
Training
→ many next-token predictions can be computed in parallel

Generation
→ one new token is selected at a time
```

This difference will become very important when we study KV Cache.

---

### 10.7 The LM Head

The transformer gives us a hidden representation such as:

```text
H(my)
```

But the vocabulary may contain tens of thousands of possible tokens.

The model therefore needs to convert the hidden representation into one score for every vocabulary token.

That is the job of the LM Head.

Suppose:

```text
Hidden dimension = 4096
Vocabulary size = 50,000
```

Conceptually:

```text
4096-dimensional hidden state
          ↓
       LM Head
          ↓
50,000 vocabulary scores
```

A simplified representation is:

```text
logits = H × W + b
```

where:

```text
H      = hidden representation
W      = learned vocabulary projection
b      = bias, depending on architecture
logits = one score per vocabulary token
```

The exact implementation can vary, but the conceptual job is:

> Map the contextual hidden representation into a score for every possible next token.

---

### 10.8 Vocabulary Logits

Suppose a tiny vocabulary contains:

```text
the
bank
loan
credit
pizza
elephant
```

The LM Head might produce:

```text
the        1.2
bank       3.4
loan       8.2
credit     6.7
pizza     -2.1
elephant  -4.5
```

These are **logits**.

They are raw scores, not probabilities.

They:

- can be negative
- can be greater than 1
- do not need to sum to 1

The next step is:

```text
Vocabulary Logits
        ↓
      Softmax
        ↓
Probability Distribution
```

Softmax converts the scores into probabilities over the vocabulary.

For example:

```text
loan        0.74
credit      0.18
application 0.05
account     0.02
...
```

This represents the model's distribution over possible next tokens.

---

### 10.9 Probability Distribution Is Not Yet a Selected Token

After Softmax, we have something like:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

This does **not** mean the model has already selected `A`.

It means:

> The model assigns a 50% probability to A, 30% to B, and so on, according to the current context.

A decoding strategy is still needed to turn that distribution into an actual token.

Therefore:

```text
Hidden State
    ↓
LM Head
    ↓
Logits
    ↓
Softmax
    ↓
Probability Distribution
    ↓
Decoding
    ↓
Actual Token
```

The distinction between the probability distribution and the selected token becomes important in Chapter 14.

---

### 10.10 Autoregressive Generation

Suppose our prompt is:

```text
The bank approved my
```

The model produces a next-token distribution:

```text
P(next token | "The bank approved my")
```

Suppose the selected token is:

```text
loan
```

Now the context becomes:

```text
The bank approved my loan
```

The model predicts again:

```text
P(next token | "The bank approved my loan")
```

Suppose it selects:

```text
yesterday
```

Now:

```text
The bank approved my loan yesterday
```

The loop is:

```text
Current Context
      ↓
Transformer
      ↓
Current Final Hidden State
      ↓
LM Head
      ↓
Vocabulary Logits
      ↓
Softmax
      ↓
Probability Distribution
      ↓
Decoding
      ↓
Selected Token
      ↓
Append Token
      ↓
Repeat
```

This is called **autoregressive generation** because the model's own previously generated tokens become part of the context for future predictions.

---

### 10.11 Why Does the Model Generate One Token at a Time?

At generation time, the future tokens do not exist yet.

For example:

```text
The bank approved my ???
```

The model must first choose one token.

If it chooses:

```text
loan
```

then the next prediction has access to:

```text
The bank approved my loan
```

The newly generated token therefore changes the context for the next prediction.

This gives:

```text
Prompt
  ↓
Token 1
  ↓
Token 2
  ↓
Token 3
  ↓
...
```

This sequential dependency is fundamental to autoregressive generation.

---

### 10.12 Complete Generation Pipeline

At this point, the generation-side flow is:

```text
Prompt
  ↓
Tokenization
  ↓
Token IDs
  ↓
Embeddings
  ↓
Transformer Blocks
  ↓
Final Hidden States
  ↓
Current / Last Position
  ↓
LM Head
  ↓
Vocabulary Logits
  ↓
Softmax
  ↓
Probability Distribution
  ↓
Decoding
  ↓
Selected Token
  ↓
Append Token to Context
  ↓
Repeat
```

The key transition is:

```text
Transformer
   ↓
Contextual representation
   ↓
LM Head
   ↓
Vocabulary scores
   ↓
Probability distribution
   ↓
Decoding
   ↓
Next token
```

The transformer does not directly output a word.

It produces a contextual representation from which the LM Head produces vocabulary scores, and the decoding stage converts the resulting distribution into an actual token.

---

## Lesson 11 — Feed Forward Network (FFN)

### Purpose
Attention mainly answers:
> "Which information from other tokens should I use?"

The FFN then applies a learned **non-linear transformation** to each token's representation.

Mental model:
```text
Attention → gather information
FFN       → process/refine information
```

### Structure
```text
Hidden State
     ↓
Linear Layer
     ↓
Activation (e.g. GELU/ReLU)
     ↓
Linear Layer
     ↓
New Representation
```

### Important Distinction
Attention mixes information **between tokens**.

FFN processes each token **independently**.

```text
H(The)       → FFN → H'(The)
H(Bank)      → FFN → H'(Bank)
H(Approved)  → FFN → H'(Approved)
H(My)        → FFN → H'(My)
H(Loan)      → FFN → H'(Loan)
```

The FFN does not directly compare Bank with Loan; attention already handled token-to-token interaction.

### Other Names
- Feed Forward Network
- Position-wise Feed Forward Network
- MLP (Multi-Layer Perceptron)

---

## Lesson 12 — Residual Connections

### Purpose
Instead of completely replacing a representation after attention/FFN, the transformer adds the original representation back.

Conceptually:
```text
Output = Input + Transformation(Input)
```

Example:
```text
Input:
[2, 5, 1]

Attention output:
[0.5, -1, 2]

Residual:
[2, 5, 1] + [0.5, -1, 2]
= [2.5, 4, 3]
```

### Why?
Residual/skip connections:
- Preserve useful information.
- Provide shortcuts through deep networks.
- Improve gradient flow and optimization.
- Let a layer learn an incremental transformation instead of reconstructing everything.

Mental model:
> Keep what I already know and add what this layer learned.

The same principle is used around the FFN.

---

## Lesson 13 — Layer Normalization

### Purpose
Repeated transformations and residual additions can produce poorly scaled activations.

LayerNorm normalizes the features of each token's hidden representation so later computations operate on a stable scale.

Conceptually:
```text
Hidden Representation
        ↓
    LayerNorm
        ↓
Normalized Representation
```

LayerNorm operates across the features of an individual token's representation.

It includes learned scale and shift parameters.

### Conceptual Transformer Flow
```text
Input
  ↓
Attention
  ↓
Residual Add
  ↓
LayerNorm
```

Then:
```text
LayerNorm output
  ↓
FFN
  ↓
Residual Add
  ↓
LayerNorm
```

### Architecture Note
The exact ordering of LayerNorm and residual connections differs between transformer implementations (for example, pre-norm vs. post-norm). The core roles remain:
- Residual → preserve/combine information.
- LayerNorm → stabilize activations.

---

## Lesson 14 — Decoding: From Probability Distribution to the Next Token

### 14.1 What Is Decoding?

At the end of Chapter 10, Softmax has produced a probability distribution:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

But we still need to produce one actual token.

**Decoding** is the process of converting the model's output distribution into the next token.

Conceptually:

```text
Probability Distribution
        ↓
     Decoding
        ↓
   Selected Token
```

The main selection approaches we covered are:

```text
Greedy decoding
Sampling
```

---

### 14.2 Greedy Decoding

Greedy decoding always selects the highest-probability token.

Example:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

Greedy selects:

```text
A
```

Conceptually:

```text
next_token = argmax(probabilities)
```

There is no random draw.

The intuition is:

> Pick the best-looking token right now.

---

### 14.3 Why Is It Called Greedy?

Greedy decoding makes the locally highest-probability choice at every step.

It does not explicitly search over every possible future sequence.

Therefore, a locally highest-probability choice is not necessarily guaranteed to produce the globally best complete sequence.

The mental model is:

```text
Greedy
→ locally best next token
```

This is simple and deterministic, but can be overly predictable.

---

### 14.4 Sampling From a Probability Distribution

This was one of the main cross questions.

In general statistics, "sampling" can mean selecting a subset of observations from a larger population.

That is **not** the meaning intended here.

In the phrase:

> Sampling from a probability distribution

sampling means:

> **Randomly draw one outcome according to the probabilities in the distribution.**

For example:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

Sampling produces **one token**.

A particular draw might produce:

```text
A
```

Another draw could produce:

```text
B
```

Another could produce:

```text
A
```

Another could produce:

```text
C
```

Sampling does not mean selecting multiple tokens simultaneously.

---

### 14.5 How Are Randomness and Probability Related?

This was another important cross question.

The probability distribution defines the rules of the random selection.

For example:

```text
A → 50%
B → 30%
C → 15%
D → 5%
```

The selection is random, but it is not uniformly random.

A is much more likely than D.

So:

```text
Probability Distribution
        ↓
Defines likelihood of outcomes
        ↓
Random Draw
        ↓
One Actual Outcome
```

A useful analogy is a weighted die.

The probability distribution describes how much chance each outcome receives.

Sampling is the actual random draw.

Conceptually:

```text
token ~ P(token | context)
```

The `~` means the token is drawn according to the probability distribution.

---

### 14.6 Probability Distribution vs Sampling

These are different concepts.

#### Probability Distribution

Answers:

> What are the probabilities of the possible outcomes?

```text
A → 50%
B → 30%
C → 15%
D → 5%
```

#### Sampling

Answers:

> Which one outcome do we actually draw according to those probabilities?

Example:

```text
B
```

Therefore:

```text
Probability Distribution
→ likelihood information

Sampling
→ probabilistic draw producing one outcome
```

This distinction is enough for understanding transformer decoding; no deeper probability theory is required here.

---

### 14.7 Sampling Does Not Mean Uniform Random Selection

Sampling is random, but it is **weighted by the probability distribution**.

Compare:

```text
A → 0.90
B → 0.05
C → 0.05
```

with:

```text
A → 0.33
B → 0.33
C → 0.34
```

In the first distribution, sampling overwhelmingly selects A.

In the second, all three outcomes are approximately equally likely.

Therefore:

```text
Random selection
≠
Uniform selection
```

Sampling means:

```text
Random selection
according to the model's probabilities
```

---

### 14.8 Greedy vs Sampling

Given:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

Greedy:

```text
Always choose A.
```

Sampling:

```text
A is most likely,
but B, C and D can also be selected
according to their probabilities.
```

The key difference is:

```text
Greedy
→ deterministic argmax

Sampling
→ probabilistic draw
```

These are alternative ways of selecting the next token.

---

### 14.9 Temperature

Temperature controls the sharpness of the distribution used for token selection.

It operates on the logits **before Softmax**.

The pipeline is:

```text
Logits
  ↓
Divide by Temperature
  ↓
Softmax
  ↓
Probability Distribution
```

Conceptually:

```text
P_i = exp(z_i / T) / Σ exp(z_j / T)
```

where:

```text
z_i = logit
T   = temperature
```

---

### 14.10 Why Does Lower Temperature Sharpen the Distribution?

This was one of the main cross questions.

Suppose:

```text
A = 8
B = 4
```

At:

```text
T = 1
```

we have:

```text
A = 8
B = 4

difference = 4
```

At:

```text
T = 0.5
```

we get:

```text
A = 16
B = 8

difference = 8
```

Dividing by a value smaller than 1 increases the magnitude of the logits, and importantly, increases the relative separation between them.

Softmax therefore gives even more preference to the higher-scoring token.

So:

```text
Lower T
   ↓
Larger relative logit differences
   ↓
Sharper Softmax distribution
   ↓
Less randomness
   ↓
More deterministic behavior
```

As temperature approaches zero, behavior approaches greedy selection.

The precise idea is not simply "the maximum gets bigger."

The important point is:

> **The differences between logits become larger relative to the scale used by Softmax, so Softmax becomes more concentrated.**

---

### 14.11 Higher Temperature

When:

```text
T > 1
```

the logits are divided by a larger value.

Their differences become smaller.

Softmax therefore becomes flatter.

Conceptually:

```text
Higher T
   ↓
Smaller relative logit differences
   ↓
Flatter probability distribution
   ↓
More alternatives receive meaningful probability
   ↓
More randomness/diversity
```

Temperature changes the output distribution; it does not make the model more intelligent.

It does not change:

- model weights
- learned knowledge
- hidden representations
- reasoning capability

---

### 14.12 Top-k Sampling

If we sample from the entire vocabulary, extremely unlikely tokens remain technically possible.

Top-k filters the candidate set.

It means:

> Keep the `k` highest-probability tokens.

Example:

```text
A → 0.50
B → 0.25
C → 0.15
D → 0.07
E → 0.03
```

With:

```text
top-k = 3
```

keep:

```text
A
B
C
```

Discard:

```text
D
E
```

---

### 14.13 Why Does Top-k Require Renormalization?

After filtering:

```text
A → 0.50
B → 0.25
C → 0.15
```

the probabilities sum to:

```text
0.90
```

not 1.

So we renormalize:

```text
A → 0.50 / 0.90 ≈ 0.556
B → 0.25 / 0.90 ≈ 0.278
C → 0.15 / 0.90 ≈ 0.167
```

Now the remaining candidates form a valid probability distribution.

Then we sample one token.

---

### 14.14 Top-k Is a Filter, Not the Random Draw

This was another cross clarification.

It is better to say:

> Top-k filters the probability distribution **before** the sampling step.

The flow is:

```text
Probability Distribution
        ↓
      Top-k
        ↓
Filtered Distribution
        ↓
   Renormalize
        ↓
     Sampling
        ↓
    One Token
```

Top-k itself does not select the final token.

---

### 14.15 Top-p / Nucleus Sampling

Top-p also filters the candidate set, but instead of using a fixed number of candidates, it uses a probability-mass threshold.

It means:

> Keep the smallest set of highest-probability tokens whose cumulative probability reaches at least `p`.

Example:

```text
A → 0.40
B → 0.30
C → 0.20
D → 0.05
E → 0.05
```

For:

```text
top-p = 0.75
```

accumulate in descending order:

```text
A       = 0.40
A + B   = 0.70
A+B+C   = 0.90
```

The threshold has now been crossed.

Therefore keep:

```text
A
B
C
```

and discard D/E.

Then renormalize and sample.

---

### 14.16 Cross Question — Why Don't We Keep D Too?

Because Top-p keeps the **smallest set** that reaches or exceeds the threshold.

Once:

```text
A + B + C = 0.90
```

and:

```text
0.90 ≥ 0.75
```

we stop.

We do not continue adding tokens simply to make the cumulative probability closer to 1.

---

### 14.17 Cross Question — What If Two Tokens Have Equal Probability?

Suppose two tokens have exactly the same probability around the cutoff.

The mathematical concept itself does not define a unique tie order.

An implementation needs some ordering/tie-breaking behavior.

The important Top-p rule remains:

```text
Consider candidates in descending probability order
        ↓
Accumulate probability mass
        ↓
Stop when cumulative probability ≥ p
```

The equal-probability edge case is an implementation detail, not a central part of the Top-p concept.

---

### 14.18 Top-k vs Top-p

The conceptual difference is:

```text
Top-k
→ fixed number of candidates

Top-p
→ adaptive number of candidates based on probability mass
```

For example:

```text
top-k = 5
```

always keeps five candidates.

But:

```text
top-p = 0.90
```

may keep:

```text
2 tokens
```

if the model is highly confident, or:

```text
10+ tokens
```

if the model's probability distribution is more spread out.

This is why Top-p adapts to the model's uncertainty.

---

### 14.19 How Greedy, Sampling, Temperature, Top-k and Top-p Fit Together

This was the most important architecture-level cross question in the decoding discussion.

A clean mental model is:

```text
                         Logits
                           ↓
                      Temperature
                           ↓
                        Softmax
                           ↓
                 Probability Distribution
                           │
                 ┌─────────┴─────────┐
                 ↓                   ↓
              Greedy              Sampling
                 ↓                   ↓
              Argmax          Top-k / Top-p
                                     ↓
                                Renormalize
                                     ↓
                                   Sample
                 ↓                   ↓
                 └─────────┬─────────┘
                           ↓
                     Selected Token
```

### Greedy path

```text
Logits
  ↓
Softmax
  ↓
Probability Distribution
  ↓
Argmax
  ↓
Token
```

### Sampling path

```text
Logits
  ↓
Temperature
  ↓
Softmax
  ↓
Probability Distribution
  ↓
(optional Top-k / Top-p)
  ↓
Renormalize
  ↓
Sampling
  ↓
Token
```

Therefore:

```text
Greedy vs Sampling
→ alternative token-selection strategies

Top-k / Top-p
→ candidate filtering mechanisms for sampling

Temperature
→ changes the logit scale before Softmax
```

They are not all the same type of operation.

---

### 14.20 Complete Decoding Mental Model

```text
                 LOGITS
                    ↓
               Temperature
                    ↓
                 Softmax
                    ↓
          Probability Distribution
                    │
          ┌─────────┴─────────┐
          │                   │
       Greedy              Sampling
          │                   │
       Argmax           Top-k / Top-p
          │                   │
          │              Renormalize
          │                   │
          │                Random Draw
          │                   │
          └─────────┬─────────┘
                    ↓
               Next Token
```

The important conceptual separation is:

```text
Probability Distribution
→ describes the model's likelihoods

Decoding
→ turns those likelihoods into an actual token

Greedy
→ deterministic argmax

Sampling
→ random draw according to probabilities

Top-k / Top-p
→ restrict candidates before sampling

Temperature
→ changes the distribution before sampling
```

---

### 14.21 Decoding Inside the Autoregressive Loop

Once a token is selected, it is appended to the context.

For example:

```text
The bank approved my
          ↓
        loan
          ↓
The bank approved my loan
```

Then the entire next-token prediction process is repeated.

Conceptually:

```text
Current Context
      ↓
Transformer
      ↓
Final Hidden State
      ↓
LM Head
      ↓
Logits
      ↓
Temperature / Softmax
      ↓
Probability Distribution
      ↓
Decoding
      ↓
Next Token
      ↓
Append
      ↓
Repeat
```

So decoding is one part of the larger autoregressive generation loop.

---

### 14.22 Final Generation Pipeline

Putting Chapters 10 and 14 together:

```text
Prompt
  ↓
Tokenization
  ↓
Token IDs
  ↓
Embeddings
  ↓
Transformer Blocks
  ↓
Final Hidden States
  ↓
Current / Last Position
  ↓
LM Head
  ↓
Vocabulary Logits
  ↓
Temperature
  ↓
Softmax
  ↓
Probability Distribution
  ↓
Decoding
  ↓
Selected Token
  ↓
Append Token to Context
  ↓
Repeat
```

The transformer does not directly output a word.

It produces a contextual hidden representation.

The LM Head converts that representation into vocabulary logits.

Softmax turns those logits into a probability distribution.

Decoding converts that distribution into an actual token.

The selected token is then appended to the context and the process repeats.

---

### 14.23 What Comes Next?

The decoding pipeline now works conceptually.

The next problem is efficiency.

If we generate:

```text
Token 1
Token 2
Token 3
Token 4
...
```

a naive implementation can repeatedly recompute attention information that was already calculated.

The next major concept is therefore:

> **KV Cache — how autoregressive inference avoids unnecessary repeated attention computation.**
