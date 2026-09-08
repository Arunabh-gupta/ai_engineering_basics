# Chapter 2 — Prompt Engineering

## Goal

Learn how to design prompts that are clearer, more predictable, reusable, and easier to evaluate.

Prompt engineering is not about clever wording. It is about reducing ambiguity in model behavior.

## Core Mental Model

A prompt is part of application logic.

Poor prompt:

```text
Classify this message.
```

Better prompt:

```text
role
        ↓
task
        ↓
labels / criteria
        ↓
constraints
        ↓
output format
        ↓
input
```

The more important the output is to the application, the more explicit the prompt should be.

## Basic Prompt

A basic prompt is short and direct.

Example:

```text
Classify the urgency of this message: <message>
```

Pros:

- fast to write
- useful for exploration
- good for quick experiments

Cons:

- leaves too much guesswork to the model
- output format may vary
- harder to parse or evaluate
- model may optimize for a generic answer instead of the application need

## Structured Prompt

A structured prompt gives the model role, task, labels, criteria, and output format.

Example structure:

```text
You are a customer support triage assistant.

Classify the urgency into:

- low: general question, no immediate impact
- medium: issue affects usage but has a workaround
- high: user is blocked, money is involved, or there is time pressure

Return:

Urgency: <low | medium | high>
Reason: <one short sentence>

Customer message:
<message>
```

Why this is better:

- reduces ambiguity
- gives explicit decision boundaries
- makes outputs easier to compare
- makes evaluation simpler
- improves consistency

## Few-Shot Prompt

Few-shot prompting gives examples before the actual task.

Use it when the model may not understand your exact requirement from instructions alone.

Good few-shot examples:

- are fixed examples
- cover important labels or edge cases
- match the desired output format
- do not conflict with the final task
- are separate from the actual input

Important pitfall:

Do not accidentally use the real input as one of the examples with a fixed label. That teaches the model the wrong thing.

Correct shape:

```text
Examples:

Message: How do I change my profile picture?
Urgency: low
Reason: ...

Message: My export feature is failing, but I can still view reports.
Urgency: medium
Reason: ...

Message: Our team cannot log in before a board meeting.
Urgency: high
Reason: ...

Now classify this message:
<actual input>
```

## Reusable Prompt Templates

A reusable template function builds a prompt from variables.

Instead of hardcoding every prompt, pass values such as:

- role
- labels
- output format
- input message

Example:

```python
def classification_prompt(
    message: str,
    role: str,
    labels: dict[str, str],
    output_format: str,
) -> str:
    ...
```

Why this matters:

- avoids copy-paste
- keeps prompt structure consistent
- supports dynamic requirements
- makes prompts easier to test
- reduces bugs when many prompts share a common shape

Rule of thumb:

```text
One-off experiment → direct prompt string
Repeated application behavior → reusable prompt template
```

## Prompt Evaluation

Prompt evaluation asks whether the model output followed the intended behavior.

For the urgency classifier, simple checks included:

- contains `Urgency:`
- contains `Reason:`
- uses one of `low`, `medium`, `high`

This is useful but shallow.

Limitation:

Checking whether a word exists does not prove the answer is correct.

Example:

```text
Urgency: not high
```

This contains the word `high`, but it may not be a valid classification.

Better evaluation should eventually:

- parse the output structure
- extract the actual label
- validate the label against allowed values
- check whether the reason is relevant
- compare against expected/golden answers

Chapter 3 improves this by using JSON and Pydantic validation.

## Fair Prompt Comparison

To compare prompt styles fairly:

- use the same input message
- use the same model
- use the same temperature/settings
- compare against the same criteria
- inspect both format and correctness

Changing model, input, and prompt at the same time makes comparison noisy.

## Interview Takeaways

Strong answers should mention:

- basic prompts are flexible but inconsistent
- structured prompts reduce ambiguity
- few-shot examples teach desired behavior and boundaries
- bad examples can mislead the model
- reusable templates make prompts maintainable
- simple string checks are not enough for reliable evaluation
- production systems need stricter validation before trusting model output

## Key Takeaway

Prompt engineering is application design.

The goal is to turn an ambiguous natural-language request into a controlled instruction that produces useful, predictable, and testable output.
