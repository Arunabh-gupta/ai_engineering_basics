# AI Engineering — Generation-Side Notes
## Lessons 10–12: Contextual Representations, Generation, Decoding & Sampling

> These notes continue from the earlier transformer lessons. They intentionally focus on the new concepts we covered in this conversation, including the user's cross-questions and the clarifications that resolved them.

---

# Lesson 10 — From Contextual Representations to Generation

## 1. Where we start

Given a prompt such as:

```text
The bank approved my
```

the sequence passes through:

```text
Text
 ↓
Tokenization
 ↓
Token IDs
 ↓
Embedding Lookup
 ↓
Initial Embeddings
 ↓
Transformer Blocks
 ↓
Final Hidden States
```

At the end, we have one final hidden representation for each token:

```text
H(The)
H(bank)
H(approved)
H(my)
```

These are also called:

- hidden states
- hidden representations
- contextual representations

They are NOT the original embedding vectors.

---

## 2. Embedding vs hidden representation

The embedding matrix provides a general learned representation of a token.

For example:

```text
bank
 ↓
Embedding(bank)
```

The same token has the same initial embedding lookup regardless of context.

But transformer processing makes the representation contextual.

Example:

```text
The bank approved my loan
```

can produce a contextual representation of `bank` associated with a financial institution.

Whereas:

```text
The fisherman sat near the bank
```

can produce a different contextual representation associated with a river bank.

Conceptually:

```text
Embedding(bank)
      ↓
Transformer processing
      ↓
Contextual representation of bank
```

The original embedding is the starting representation; the hidden state is the representation after contextual processing.

---

# 3. What does the final hidden state contain?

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

Because the model is autoregressive/causally masked, the final position `H(my)` can incorporate information from:

```text
The
bank
approved
my
```

but not from future tokens.

A hidden state is a high-dimensional vector.

It is NOT:

- a word
- a probability distribution
- the answer itself

Instead, it is a contextual representation from which the model can derive the next-token distribution.

Important mental model:

```text
Hidden state
    ↓
representation used to predict the next token
```

---

# 4. Why does the LM Head use the last token's hidden representation?

This was an important cross-question.

Suppose:

```text
The bank approved my
```

produces:

```text
H(The)
H(bank)
H(approved)
H(my)
```

We are asking:

> What token should come after `my`?

Therefore, we need:

```text
H(my)
```

The LM Head itself does NOT intrinsically "look for the last token."

It is essentially a function applied to a hidden state:

```text
LM_Head(H) → vocabulary logits
```

It could be applied to any position.

The reason the last position matters during generation is that each position predicts the token immediately after itself.

Therefore:

```text
H(The)       → prediction of bank
H(bank)      → prediction of approved
H(approved)  → prediction of my
H(my)        → prediction of loan
```

The current final position is the only unanswered next-token prediction.

### Key mental model

The last hidden state is not special because it is "last."

It is special because it represents the **current prediction position**.

As generation proceeds, the prediction position moves:

```text
The bank approved my
                  ↑
             predict here
                  ↓
                 loan

The bank approved my loan
                       ↑
                  predict here
                       ↓
                    next token
```

---

# 5. Training vs generation

This distinction is extremely important.

## During training

The entire sequence can be provided at once:

```text
The bank approved my loan
```

Causal masking allows predictions at every position:

```text
The       → bank
bank      → approved
approved  → my
my        → loan
```

So many next-token predictions can be computed in parallel.

Conceptually:

```text
H(The)       → LM Head → P(bank)
H(bank)      → LM Head → P(approved)
H(approved)  → LM Head → P(my)
H(my)        → LM Head → P(loan)
```

## During generation

The future is unknown.

We have:

```text
The bank approved my
```

and want:

```text
loan
```

After choosing `loan`, the context becomes:

```text
The bank approved my loan
```

and we predict the next token.

Therefore:

```text
Training:
many positions can be predicted in parallel.

Generation:
one new token is selected at a time.
```

This difference will become important for understanding KV Cache.

---

# 6. LM Head

The LM Head maps a hidden representation into a score for every vocabulary token.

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

A simplified mathematical representation is:

```text
logits = H × W + b
```

where:

- `H` = hidden representation
- `W` = learned vocabulary projection
- `b` = bias, depending on the architecture
- `logits` = one score per vocabulary token

The exact implementation can vary, but the core idea is:

> Convert the contextual hidden representation into one score for every possible next token.

---

# 7. Logits are not probabilities

Example:

```text
loan        8.2
credit      6.7
application 5.4
bank        3.4
pizza      -2.1
elephant    -4.5
```

These are logits.

They do NOT have to:

- be between 0 and 1
- sum to 1
- be positive

They are raw scores.

Then:

```text
Vocabulary Logits
      ↓
    Softmax
      ↓
Probability Distribution
```

---

# 8. Probability distribution

Softmax turns the vocabulary logits into probabilities.

Example:

```text
loan        0.74
credit      0.18
application 0.05
account     0.02
...
```

This represents approximately:

```text
P(next token | current context)
```

Important:

At this point, the model has NOT necessarily selected a token.

It has produced a probability distribution over possible next tokens.

---

# 9. Decoding

Decoding is the process of turning the probability distribution into an actual next token.

Pipeline:

```text
Final Hidden State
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
```

There are different decoding strategies.

---

# 10. Greedy decoding

Greedy decoding simply chooses the highest-probability token.

Mathematically:

```text
next_token = argmax(probabilities)
```

Example:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

Greedy chooses:

```text
A
```

No random selection is involved.

### Why "greedy"?

It chooses the locally highest-probability option at each step.

It is locally optimal, but not necessarily globally optimal for an entire generated sequence.

---

# 11. Sampling

This was an important terminology cross-question.

In general statistics, "sampling" often means selecting a subset from a larger population.

In LLM decoding, the phrase is specifically:

> **Sampling from a probability distribution.**

Here, sampling means:

> Randomly draw ONE outcome according to the probabilities in the distribution.

Example:

```text
A → 0.50
B → 0.30
C → 0.15
D → 0.05
```

Sampling does NOT mean:

```text
A + B + C
```

or selecting multiple tokens.

It means selecting one token.

A possible outcome is:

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

The probabilities determine how likely each outcome is.

---

# 12. How probability and randomness are related

This was another important cross-question.

A probability distribution defines the rules of the random selection.

Example:

```text
A → 50%
B → 30%
C → 15%
D → 5%
```

The selection is random, but NOT uniformly random.

A is much more likely than D.

Therefore:

```text
Probability distribution
        ↓
defines likelihood of outcomes
        ↓
Random draw
        ↓
one actual outcome
```

A useful analogy is a weighted wheel/die.

The distribution describes how much chance each outcome receives.

Sampling is the actual random draw.

Mathematically, we can write:

```text
token ~ P(token | context)
```

The `~` means that the token is drawn according to the specified probability distribution.

---

# 13. Sampling vs probability distribution

These are different things.

### Probability distribution

Answers:

> "What are the probabilities of the possible outcomes?"

Example:

```text
A → 50%
B → 30%
C → 15%
D → 5%
```

### Sampling

Answers:

> "Which one outcome do we actually get from those probabilities?"

Example:

```text
B
```

So:

```text
Probability distribution = likelihood information

Sampling = actual probabilistic draw
```

---

# 14. Greedy vs sampling

These are alternative selection strategies.

After Softmax:

```text
Probability Distribution
          │
     ┌────┴────┐
     ↓         ↓
  Greedy    Sampling
     ↓         ↓
  argmax    random draw
     ↓         ↓
  Token      Token
```

Greedy:

```text
A → 0.50
B → 0.30
C → 0.15

Always choose A.
```

Sampling:

```text
A → 0.50
B → 0.30
C → 0.15

A is most likely,
but B/C can sometimes be selected.
```

Sampling does NOT mean choosing multiple tokens.

---

# 15. Temperature

Temperature changes the shape of the probability distribution.

It acts on the logits BEFORE Softmax.

Pipeline:

```text
Logits
  ↓
Divide logits by temperature
  ↓
Softmax
  ↓
Probability distribution
```

Formula:

```text
P_i = exp(z_i / T) / Σ exp(z_j / T)
```

where:

- `z_i` = logit
- `T` = temperature

---

## Lower temperature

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

gap = 4
```

At:

```text
T = 0.5
```

we get:

```text
A = 16
B = 8

gap = 8
```

The relative differences between logits become larger.

Softmax therefore becomes more concentrated around the high-scoring tokens.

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

As temperature approaches zero, behavior approaches greedy selection.

---

## Higher temperature

Dividing by a larger number reduces the differences between logits.

Therefore Softmax produces a flatter distribution.

Mental model:

```text
Higher T
   ↓
Flatter distribution
   ↓
More possible tokens have meaningful probability
   ↓
More randomness/diversity
```

Important:

> Temperature does NOT make the model more intelligent.

It changes the distribution/selection behavior, not the model's learned knowledge or reasoning capability.

---

# 16. Top-k Sampling

Top-k restricts sampling to the `k` highest-probability tokens.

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

The remaining probabilities no longer sum to 1:

```text
0.50 + 0.25 + 0.15 = 0.90
```

So they are renormalized:

```text
A → 0.50 / 0.90 ≈ 0.556
B → 0.25 / 0.90 ≈ 0.278
C → 0.15 / 0.90 ≈ 0.167
```

Then sample ONE token from the filtered distribution.

### Important mental model

Top-k is NOT itself sampling.

It is a filtering step before sampling.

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

# 17. Top-p / Nucleus Sampling

Top-p keeps the smallest set of highest-probability tokens whose cumulative probability reaches at least `p`.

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
A+B+C   = 0.90  ← crosses 0.75
```

Therefore keep:

```text
A
B
C
```

D and E are discarded.

Then renormalize and sample.

### Important correction from the discussion

The cutoff is reached as soon as cumulative probability is at least `p`.

So we do NOT keep D just because D would make the cumulative probability "more exact."

We stop at the smallest qualifying set.

---

# 18. Top-k vs Top-p

### Top-k

Fixed number of candidates:

```text
top-k = 5
→ always keep 5 tokens
```

### Top-p

Adaptive number of candidates:

```text
top-p = 0.90
→ keep however many tokens are required to cover 90% probability mass
```

Therefore:

```text
Top-k → fixed candidate count

Top-p → probability-mass threshold
```

Top-p adapts to the shape of the distribution.

If the model is highly confident, only a few tokens may be needed.

If the model is uncertain, many tokens may be needed.

---

# 19. Cross-question: What if Top-p has equal probabilities?

If two tokens have exactly the same probability around the cutoff, the conceptual mathematical rule does not inherently specify a unique tie order.

An implementation needs some ordering/tie-breaking behavior.

The important part is:

```text
Sort/consider candidates by probability
→ accumulate
→ stop once cumulative probability reaches p
```

In ordinary cases, equal-probability ties do not matter to the main conceptual understanding.

---

# 20. Cross-question: Do Greedy, Sampling, Top-k and Top-p work together?

The clean mental model is:

```text
                     Logits
                       ↓
                  Temperature
                       ↓
                    Softmax
                       ↓
              Probability Distribution
                       │
              ┌────────┴─────────┐
              ↓                  ↓
           Greedy             Sampling
              ↓                  ↓
           Argmax          Top-k / Top-p
                                 ↓
                            Renormalize
                                 ↓
                              Sample
              ↓                  ↓
              └────────┬─────────┘
                       ↓
                 Selected Token
```

### Greedy path

```text
Probability distribution
        ↓
      argmax
        ↓
      Token
```

### Sampling path

```text
Probability distribution
        ↓
(optional Top-k / Top-p)
        ↓
   Renormalize
        ↓
     Random draw
        ↓
      Token
```

Top-k and Top-p are generally filtering mechanisms used with the sampling path.

Temperature modifies the logits before Softmax.

---

# 21. Autoregressive Generation

Once a token is selected, it is appended to the context.

Example:

```text
The bank approved my
          ↓
        loan
          ↓
The bank approved my loan
```

Then the model predicts again:

```text
P(next token | "The bank approved my loan")
```

Suppose it selects:

```text
yesterday
```

Then:

```text
The bank approved my loan yesterday
```

And so on.

The generation loop is:

```text
Current Context
      ↓
Transformer forward pass
      ↓
Final hidden representation
      ↓
LM Head
      ↓
Vocabulary logits
      ↓
Temperature / Softmax
      ↓
Probability distribution
      ↓
Decoding
      ↓
Selected token
      ↓
Append token
      ↓
Repeat
```

This is called **autoregressive generation** because the model's own previous outputs become part of the context used for future predictions.

---

# 22. Complete generation-side mental model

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
Final Hidden State at current position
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
Append to Context
  ↓
Repeat
```

---

# 23. Key distinctions to retain

### Embedding

```text
Token ID
   ↓
Embedding Matrix
   ↓
General learned representation
```

### Hidden state

```text
Embedding
   ↓
Transformer processing
   ↓
Contextual representation
```

### Logit

```text
Hidden state
   ↓
LM Head
   ↓
Raw score for a vocabulary token
```

### Probability

```text
Logits
   ↓
Softmax
   ↓
Probability distribution
```

### Decoding

```text
Probability distribution
   ↓
Decision process
   ↓
Actual next token
```

### Sampling

```text
Probability distribution
   ↓
Random draw according to probabilities
   ↓
One token
```

### Top-k

```text
Keep k highest-probability candidates
```

### Top-p

```text
Keep smallest set covering probability mass p
```

### Temperature

```text
Change the sharpness of the distribution
```

---

# 24. The most important conceptual chain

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

The next major question for the course is no longer:

> "How do we choose the token?"

We now need to ask:

> **"How can we perform this repeated generation efficiently?"**

That leads directly to **KV Cache**.
