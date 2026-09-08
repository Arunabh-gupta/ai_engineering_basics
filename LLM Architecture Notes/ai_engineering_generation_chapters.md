# AI Engineering Notes — Generation Side

## Chapter 1 — From Contextual Representations to Generation

### 1.1 Where We Are in the LLM Pipeline

Up to this point, we have followed the input through the transformer:

```text
Text
 ↓
Tokenization
 ↓
Token IDs
 ↓
Embedding Lookup
 ↓
Transformer Blocks
 ↓
Final Hidden States
```

For a prompt such as:

```text
The bank approved my
```

the final transformer output contains a hidden representation for each token:

```text
H(The)
H(bank)
H(approved)
H(my)
```

These are called:

- Hidden states
- Hidden representations
- Contextual representations

They are different from the original embedding vectors.

The embedding is the token's initial learned representation. Transformer processing changes those representations based on context.

---

### 1.2 Embedding vs Contextual Representation

Consider the token:

```text
bank
```

The embedding lookup for `bank` starts from the same learned vector regardless of the sentence.

But:

```text
The bank approved my loan
```

and:

```text
The fisherman sat near the bank
```

give the transformer different surrounding context.

Therefore, after transformer processing, the representation of `bank` can be different in the two sentences.

Conceptually:

```text
Embedding(bank)
      ↓
Transformer processing
      ↓
Contextual representation of bank
```

The earlier notes describe this progression as:

```text
Embedding Matrix
      ↓
Transformer Block 1
      ↓
Contextual Representation
      ↓
Transformer Block 2
      ↓
Richer Representation
      ↓
...
      ↓
Final Hidden Representation
```

The important distinction is:

```text
Embedding
→ general learned representation

Hidden State
→ contextual representation produced by transformer processing
```

---

### 1.3 What Does the Final Hidden State Represent?

Suppose the input is:

```text
The bank approved my
```

After all transformer blocks:

```text
H(The)
H(bank)
H(approved)
H(my)
```

The hidden state is a high-dimensional vector.

It is not:

- a word
- a token ID
- a probability
- the answer itself

Instead, it is a contextual representation from which the model can derive the next-token distribution.

For the final position:

```text
H(my)
```

the representation incorporates information from the context available to that position.

This is why the transformer can use the representation to answer:

```text
"What should come after my?"
```

---

### 1.4 Cross Question — Why Does the LM Head Use the Last Token's Hidden Representation?

This was an important architectural question.

If we have:

```text
The bank approved my
```

we get:

```text
H(The)
H(bank)
H(approved)
H(my)
```

Why do we use `H(my)` for the next-token prediction?

Because each position corresponds to a prediction of the token immediately following that position.

Conceptually:

```text
H(The)       → predict bank
H(bank)      → predict approved
H(approved)  → predict my
H(my)        → predict loan
```

Therefore, if our current sequence ends at `my`, the unanswered prediction is:

```text
What comes after my?
```

So we need:

```text
H(my)
```

The LM Head does **not** intrinsically know that the last token is special.

It is better to think of the LM Head as a function:

```text
LM_Head(H) → vocabulary logits
```

It can be applied to the hidden state at any position.

The reason we use the last position during generation is:

> The last position is the current position whose next token we need to predict.

A useful mental model is:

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

### 1.5 Training vs Generation

This distinction explains why the last hidden state is used during generation but every position can matter during training.

During training, we can provide the entire sequence:

```text
The bank approved my loan
```

and use causal masking so that every position predicts the next token without seeing the future.

Conceptually:

```text
The       → bank
bank      → approved
approved  → my
my        → loan
```

These predictions can be computed in parallel.

During generation, the future is unknown.

We have:

```text
The bank approved my
```

and need:

```text
loan
```

After selecting `loan`, the context becomes:

```text
The bank approved my loan
```

and we predict the next token.

Therefore:

```text
Training
→ many next-token predictions can be computed in parallel

Generation
→ one new token is selected at a time
```

This distinction will become particularly important when we study KV Cache.

---

## Chapter 2 — The LM Head and Vocabulary Projection

### 2.1 The Problem

The transformer gives us:

```text
H(my)
```

But this is just a vector.

We ultimately need to answer:

> Which token should come next?

Suppose the vocabulary contains 50,000 tokens.

We need to evaluate the current hidden representation against all possible vocabulary tokens.

So we need a mapping:

```text
Hidden representation
        ↓
one score for every vocabulary token
```

This is the role of the LM Head.

---

### 2.2 What the LM Head Does

Suppose:

```text
Hidden dimension = 4096
Vocabulary size = 50,000
```

Then conceptually:

```text
4096-dimensional hidden state
          ↓
       LM Head
          ↓
50,000 vocabulary scores
```

A simplified mathematical representation is:

```text
logits = H × W + b
```

where:

```text
H     = hidden representation
W     = learned vocabulary projection
b     = bias, depending on architecture
logits = one score per vocabulary token
```

The exact implementation can vary, but the conceptual purpose is:

> Convert the contextual hidden representation into a score for every possible next token.

---

### 2.3 Why Does the LM Head Produce One Score per Vocabulary Token?

Imagine a tiny vocabulary:

```text
0 → the
1 → bank
2 → loan
3 → credit
4 → pizza
5 → elephant
```

The LM Head might produce:

```text
the       → 1.2
bank      → 3.4
loan      → 8.2
credit    → 6.7
pizza     → -2.1
elephant  → -4.5
```

These are logits.

They tell us how strongly the model scores each possible next token.

At this point, no token has been selected.

---

### 2.4 Logits Are Not Probabilities

Logits:

```text
loan       8.2
credit     6.7
bank       3.4
pizza     -2.1
elephant   -4.5
```

are not probabilities.

They:

- can be negative
- can be greater than 1
- do not sum to 1

They are raw scores.

The next stage is:

```text
Vocabulary Logits
        ↓
      Softmax
        ↓
Probability Distribution
```

This connects directly to the Softmax lesson we already covered.

---

## Chapter 3 — From Logits to a Probability Distribution

### 3.1 Why Do We Need a Probability Distribution?

The LM Head gives us raw scores.

For example:

```text
loan       8.2
credit     6.7
application 5.4
account     4.1
pizza      -2.1
```

We want to turn these into something that expresses relative likelihood:

```text
loan        0.74
credit      0.18
application 0.05
account     0.02
...
```

Softmax does this.

The result is a probability distribution over the vocabulary.

Conceptually:

```text
Hidden State
     ↓
LM Head
     ↓
Logits
     ↓
Softmax
     ↓
P(next token | current context)
```

---

### 3.2 Important Distinction: Probability Distribution vs Selected Token

After Softmax, we have:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

This tells us:

> What probabilities does the model assign to the possible next tokens?

But nothing has necessarily been selected yet.

The probability distribution is the **likelihood information**.

A decoding method turns that distribution into an **actual token**.

Therefore:

```text
Probability distribution
→ describes possible outcomes

Decoding
→ produces one actual outcome
```

This distinction is important for understanding sampling.

---

## Chapter 4 — Autoregressive Generation

### 4.1 The Basic Generation Loop

Suppose our prompt is:

```text
The bank approved my
```

The model produces:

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

The model runs again:

```text
P(next token | "The bank approved my loan")
```

Suppose it produces:

```text
yesterday
```

Now:

```text
The bank approved my loan yesterday
```

And the process continues.

Conceptually:

```text
Current Context
      ↓
Transformer
      ↓
Final Hidden Representation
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

---

### 4.2 Why Is It Called Autoregressive?

The model's previous output becomes part of the input context for the next prediction.

Example:

```text
"The bank approved my"
          ↓
        "loan"
          ↓
"The bank approved my loan"
          ↓
     "yesterday"
          ↓
"The bank approved my loan yesterday"
```

The model therefore generates a sequence one token at a time, with its previous outputs feeding into future predictions.

---

### 4.3 The Important Training vs Inference Difference

During training:

```text
The bank approved my loan
```

can be processed in parallel, with causal masking enforcing the correct information flow.

During generation:

```text
The bank approved my
```

we do not know `loan` yet.

So we must:

```text
predict → append → predict → append → ...
```

Generation is therefore sequential even though training can exploit parallel computation.

---

## Chapter 5 — Decoding

### 5.1 What Is Decoding?

Once Softmax produces:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

we still need an actual next token.

Decoding is the process of deciding which token to output from this distribution.

Two important broad approaches are:

```text
Greedy decoding
Sampling
```

---

### 5.2 Greedy Decoding

Greedy decoding chooses the token with the maximum probability.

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

---

### 5.3 Why Is It Called Greedy?

At every step, greedy decoding chooses the locally highest-probability token.

It does not explicitly search over all possible future sequences.

Therefore, a locally highest-probability choice does not necessarily guarantee the globally best complete sequence.

The important idea is:

```text
Greedy
→ choose the best-looking token right now
```

---

## Chapter 6 — Sampling From a Probability Distribution

### 6.1 Why the Word "Sampling"?

A cross-question came up here because "sampling" in statistics often means selecting a subset from a large population.

That is a different usage.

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

Sampling means producing ONE token.

A possible result is:

```text
A
```

Another run could produce:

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

It does NOT mean selecting multiple tokens simultaneously.

---

### 6.2 How Are Probability and Randomness Related?

This was another important cross-question.

A probability distribution defines the rules of the random selection.

For example:

```text
A → 50%
B → 30%
C → 15%
D → 5%
```

The selection is random, but it is not uniformly random.

A is much more likely to be selected than D.

Therefore:

```text
Probability Distribution
        ↓
defines likelihood of outcomes
        ↓
Random Draw
        ↓
one actual outcome
```

A useful analogy is a weighted die.

The probability distribution tells us how much chance each outcome gets.

Sampling is the actual random draw.

Mathematically, this can be written conceptually as:

```text
token ~ P(token | context)
```

The `~` means the token is drawn according to that probability distribution.

---

### 6.3 Probability Distribution vs Sampling

These are not the same thing.

#### Probability distribution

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

```text
B
```

Therefore:

```text
Probability distribution
→ likelihood information

Sampling
→ probabilistic draw producing one outcome
```

---

### 6.4 Sampling vs Greedy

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
but B/C/D can occasionally be selected according to their probabilities.
```

The key distinction:

```text
Greedy
→ deterministic selection of argmax

Sampling
→ probabilistic selection according to the distribution
```

---

## Chapter 7 — Temperature

### 7.1 What Problem Does Temperature Solve?

The raw model distribution may be too concentrated or too flat for the desired generation behavior.

Temperature gives us a way to control the sharpness of the distribution.

It acts on logits before Softmax.

Pipeline:

```text
Logits
  ↓
Divide by temperature
  ↓
Softmax
  ↓
Probability Distribution
```

The conceptual formula is:

```text
P_i = exp(z_i / T) / Σ exp(z_j / T)
```

where:

- `z_i` is a logit
- `T` is temperature

---

### 7.2 Lower Temperature

Suppose:

```text
A = 8
B = 4
```

At:

```text
T = 1
```

the logits remain:

```text
A = 8
B = 4
```

Difference:

```text
8 - 4 = 4
```

At:

```text
T = 0.5
```

they become:

```text
A = 16
B = 8
```

Difference:

```text
16 - 8 = 8
```

The relative differences become larger.

Softmax therefore becomes more concentrated around the highest-scoring tokens.

Mental model:

```text
Lower T
   ↓
Sharper distribution
   ↓
Less randomness
   ↓
More deterministic behavior
```

As `T` approaches zero, behavior approaches greedy selection.

---

### 7.3 Higher Temperature

If `T > 1`, dividing the logits by a larger number reduces their differences.

Softmax becomes flatter.

Mental model:

```text
Higher T
   ↓
Flatter distribution
   ↓
More probability spread across alternatives
   ↓
More randomness/diversity
```

---

### 7.4 Temperature Does Not Increase Intelligence

Temperature does not change:

- model weights
- learned knowledge
- hidden representations
- reasoning capability

It changes how the output distribution is shaped and therefore how token selection behaves.

A useful mental model is:

```text
Temperature
→ controls output randomness/concentration

not

Temperature
→ controls intelligence
```

---

## Chapter 8 — Top-k Sampling

### 8.1 What Problem Does Top-k Solve?

If we sample directly from the entire vocabulary, extremely unlikely tokens technically remain candidates.

Top-k restricts the candidate set.

It says:

> Keep only the `k` highest-probability tokens.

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

### 8.2 Why Do We Need Renormalization?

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

Now they form a valid probability distribution again.

Then we sample ONE token.

---

### 8.3 Top-k Is a Filter, Not Sampling

This was clarified explicitly.

Top-k itself does not choose the final token.

It filters the candidates before sampling.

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

---

## Chapter 9 — Top-p / Nucleus Sampling

### 9.1 What Problem Does Top-p Solve?

Top-k always keeps a fixed number of candidates.

That can be too rigid.

Top-p instead says:

> Keep the smallest set of highest-probability tokens whose cumulative probability reaches at least `p`.

This makes the candidate set adaptive to the shape of the model's distribution.

---

### 9.2 Example

Suppose:

```text
A → 0.40
B → 0.30
C → 0.20
D → 0.05
E → 0.05
```

Set:

```text
top-p = 0.75
```

Accumulate in descending probability order:

```text
A       = 0.40
A + B   = 0.70
A+B+C   = 0.90
```

The threshold has been crossed.

Therefore keep:

```text
A
B
C
```

and discard D/E.

Then renormalize and sample.

---

### 9.3 Important Top-p Rule

We keep the **smallest set** that reaches or exceeds `p`.

We do not continue adding tokens after the threshold is crossed.

For the example above:

```text
A + B + C = 0.90
```

is enough.

D and E are not needed.

---

### 9.4 Cross Question — What If Two Tokens Have Equal Probability?

Suppose two tokens have exactly the same probability around the cutoff.

The conceptual rule does not inherently specify a unique tie order.

An implementation needs some ordering/tie-breaking behavior.

The key conceptual process remains:

```text
Consider candidates in probability order
        ↓
Accumulate probability mass
        ↓
Stop when cumulative probability ≥ p
```

The equal-probability edge case is an implementation detail rather than a core Top-p concept.

---

## Chapter 10 — Top-k vs Top-p

### Top-k

Keeps a fixed number of candidates.

```text
top-k = 5
→ keep exactly 5 highest-probability candidates
```

### Top-p

Keeps an adaptive number of candidates.

```text
top-p = 0.90
→ keep however many highest-probability candidates
   are needed to reach 90% cumulative probability
```

Therefore:

```text
Top-k
→ fixed candidate count

Top-p
→ probability-mass threshold
```

Top-p can keep very few candidates when the model is highly confident and more candidates when the model is uncertain.

---

## Chapter 11 — How Greedy, Sampling, Temperature, Top-k and Top-p Fit Together

This was an important architectural cross-question.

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

The important conceptual separation is:

```text
Greedy vs Sampling
→ alternative token-selection strategies

Top-k / Top-p
→ candidate filtering mechanisms used with sampling

Temperature
→ modifies the logits before Softmax
```

Top-k and Top-p therefore do not themselves perform the random draw.

---

## Chapter 12 — Complete Generation Mental Model

At this point, the entire generation pipeline is:

```text
Prompt
  ↓
Tokenization
  ↓
Embeddings
  ↓
Transformer Blocks
  ↓
Causal Attention
  ↓
Final Hidden State at Current Position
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
┌───────────────────────────────┐
│ Greedy                        │
│       OR                      │
│ Sampling → Top-k / Top-p      │
└───────────────────────────────┘
  ↓
Selected Token
  ↓
Append Token to Context
  ↓
Repeat
```

The most important conceptual chain is:

```text
Transformer
   ↓
Contextual hidden representation
   ↓
LM Head
   ↓
Vocabulary logits
   ↓
Softmax
   ↓
Probability distribution
   ↓
Decoding strategy
   ↓
Actual token
   ↓
Append token
   ↓
Repeat
```

---

# Cross-Question Summary

## Why does the LM Head use the last hidden state?

Because each position predicts the token immediately after itself.

During generation, the last position is the current position whose next token is unknown.

---

## Is the last hidden state itself the answer?

No.

It is a contextual representation.

The chain is:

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
Token
```

---

## Does sampling mean selecting multiple tokens?

No.

In "sampling from a probability distribution," sampling means drawing ONE outcome according to the distribution.

---

## How can something be both random and probability-based?

The probability distribution determines the likelihood of each random outcome.

For example:

```text
A → 70%
B → 20%
C → 10%
```

A random draw can produce A, B, or C, but A is much more likely.

---

## Is sampling the probability distribution itself?

No.

The probability distribution describes the likelihoods.

Sampling is the actual probabilistic draw that produces one outcome.

---

## Do Greedy and Sampling work together?

They are alternative selection strategies.

```text
Greedy
→ deterministic argmax

Sampling
→ probabilistic draw
```

Top-k and Top-p can filter the candidates before sampling.

---

## What does Top-k do?

Keep exactly the k highest-probability candidates, renormalize, then sample.

---

## What does Top-p do?

Keep the smallest set of highest-probability candidates whose cumulative probability reaches at least p, renormalize, then sample.

---

## What does Temperature do?

It changes the sharpness of the distribution by scaling logits before Softmax.

```text
Lower T → sharper → more deterministic
Higher T → flatter → more diverse
```

It does not change the model's intelligence.

---

# Final Mental Model

```text
                 CONTEXT
                    ↓
             Transformer
                    ↓
        Contextual Hidden State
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
          ┌─────────┴──────────┐
          │                    │
       Greedy              Sampling
          │                    │
       Argmax            Top-k / Top-p
          │                    │
          │               Renormalize
          │                    │
          │                 Random Draw
          │                    │
          └──────────┬─────────┘
                     ↓
                Next Token
                     ↓
              Append to Context
                     ↓
                  Repeat
```

## What Comes Next

The generation process above works conceptually, but there is a major efficiency problem.

If we generate:

```text
Token 1
Token 2
Token 3
Token 4
...
```

a naive implementation repeatedly recomputes attention information that was already calculated.

The next chapter therefore asks:

> **What work is being repeated during autoregressive generation, and how can we cache the useful parts?**

That is the motivation for:

# KV Cache
