# Chapter 3 — Structured Outputs

## Goal

Learn how to make model output usable by application code.

The main pattern:

```text
prompt asks for JSON
        ↓
model returns text
        ↓
json.loads()
        ↓
Pydantic validation
        ↓
typed object used by code
```

## Core Mental Model

Asking for JSON is not enough.

The model can still return:

- invalid JSON
- markdown-wrapped JSON
- missing fields
- extra fields
- wrong field types
- unsupported labels
- vague or unusable values

Structured output becomes reliable only after parsing and validation.

## JSON Parsing vs Pydantic Validation

These are different stages.

`json.loads()` checks syntax:

```text
Is this valid JSON text?
```

Pydantic checks schema:

```text
Does the parsed Python object match the expected shape and types?
```

Example parse failure:

```text
```json
{"urgency": "high"}
```
```

The markdown fence makes the raw string invalid for `json.loads()`.

Example validation failure:

```json
{
  "urgency": "critical",
  "reason": "User is blocked",
  "requires_human_review": "yes"
}
```

This may parse as JSON, but it fails the schema if `urgency` only allows `low`, `medium`, `high`, and `requires_human_review` should be boolean.

## Pydantic Schema

Example:

```python
class SupportClassification(BaseModel):
    urgency: Literal["low", "medium", "high"]
    reason: str
    requires_human_review: bool
```

Why `Literal` is useful:

- restricts values to known labels
- catches unsupported model output
- protects downstream code
- makes application behavior easier to reason about

## Prompt Design for JSON

The prompt should be explicit:

```text
Return only a valid JSON object.
Do not include markdown.
Do not include explanation outside JSON.
Use exactly these fields:
...
```

The example shown to the model should itself be valid JSON-shaped.

Good:

```json
{
  "urgency": "low | medium | high",
  "reason": "one short sentence",
  "requires_human_review": true
}
```

Avoid pseudo-JSON like:

```text
{
  "urgency": <low | medium | high>
}
```

Pseudo-JSON can encourage invalid syntax.

## Failure Modes

Common failures:

- model returns prose before JSON
- model wraps JSON in markdown
- model omits a field
- model invents a label
- model returns a string where a boolean is expected
- model returns valid JSON for the wrong schema

Handle failures by printing:

- raw model response
- parsing error or validation error
- field-level validation details where possible

## Retry and Repair

Do not blindly retry the exact same prompt forever.

Better pattern:

```text
first response fails parse/validation
        ↓
send repair prompt with raw response, schema, and error
        ↓
retry once or twice
        ↓
fail cleanly if still invalid
```

Retry can be useful, but only with feedback about what failed.

## Reusable Parsing Helper

As more schemas are added, duplicate parsing/validation code becomes risky.

Good direction:

```python
def parse_and_validate(raw_response: str, model_type: type[BaseModel]) -> BaseModel | None:
    ...
```

Benefits:

- one place for JSON parsing
- one place for validation error handling
- less duplicated code
- easier to add repair/retry later

## Chapter 3 Takeaway

Structured output is an interface contract between the model and your application.

The model produces text, but your app should only trust validated objects.

```text
raw model text is untrusted
validated Pydantic object is usable
```

## Interview Takeaways

Strong answers should mention:

- JSON prompting alone is not reliable
- parsing and validation are separate
- Pydantic protects downstream code from bad shapes and values
- `Literal` is useful for controlled labels
- markdown-wrapped JSON fails at parsing
- schema-valid output can still be semantically wrong
- repair prompts are better than blind retries
- duplicated validation logic should be extracted as projects grow
