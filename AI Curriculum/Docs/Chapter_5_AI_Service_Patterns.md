# Chapter 5 - AI Service Patterns

## Goal

Learn how to expose an AI workflow through a small, maintainable API service.

The central separation is:

```text
FastAPI route
    ↓
AI service layer
    ↓
LLM client
    ↓
provider API
```

## Responsibilities by Layer

### FastAPI Route

The route should handle HTTP concerns:

- request parsing
- request validation
- response serialization
- HTTP status codes
- API documentation

It should remain thin and should not contain model-provider logic.

### AI Service

The service should handle application behavior:

- preparing prompts
- calling the LLM client
- applying business rules
- choosing fallbacks
- translating provider failures into application-level errors

### LLM Client

The client should handle provider communication:

- constructing the API request
- timeouts
- transient provider failures
- retries with backoff
- extracting the model response

The client should return a valid response or raise a meaningful exception. It should not silently return a fake success message.

## Configuration

Configuration should be loaded from environment variables at application startup.

Typical values include:

- API key
- base URL
- model name
- temperature
- top-p value
- maximum output tokens

Secrets should be passed at runtime and should not be copied into the Docker image.

## Exception Flow

An exception travels up the active call stack until a matching handler is found:

```text
LLMClient raises TransientLLMError
        ↓
AIService lets it propagate or translates it
        ↓
FastAPI route converts it to an HTTP response
```

An unhandled exception stops the current function immediately. Lines after the failing call are skipped.

Use bare `raise` to re-raise the current exception unchanged. Use `raise NewError(...) from error` when translating it into a clearer higher-level error while preserving the original cause.

## Retry Strategy

Retry only failures that may succeed later:

- timeout
- connection failure
- rate limit
- temporary server failure

Do not retry permanent failures such as invalid credentials or malformed requests.

Use bounded retries and backoff:

```text
attempt 1 → wait 1 second
attempt 2 → wait 2 seconds
attempt 3 → fail
```

Do not sleep after the final attempt.

## API Validation

Pydantic request models protect the service boundary:

```python
class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
```

Validation should reject empty, oversized, or incorrectly typed input before making an API call.

## HTTP Error Mapping

Different failures should eventually have different responses:

- invalid request: `400` or `422`
- provider temporarily unavailable: `503`
- rate limited: `429`
- unexpected internal error: `500`

Do not expose API keys, provider internals, or sensitive exception details in responses.

## Health Checks

`GET /health` should provide a lightweight service check.

A basic health check confirms that the process is running. A deeper readiness check may also verify required configuration, but it should not make an unnecessary model API call on every health request.

## Testing

Useful test categories:

- unit tests for configuration parsing
- unit tests for retry behavior
- service tests with a mocked LLM client
- API tests for request validation and response shape
- integration tests against the real provider

Real provider tests are slower, depend on the network, and may consume API credits. Keep them separate from fast deterministic tests.

## Docker

The container should:

- install dependencies from `requirements.txt`
- copy application code
- expose the API port
- start Uvicorn
- receive secrets through runtime environment variables

Example runtime pattern:

```bash
docker run --rm -p 8000:8000 --env-file ../.env ai-curriculum-chapter5
```

## Chapter 5 Takeaway

An AI service is easier to maintain when HTTP handling, application behavior, and provider communication have separate responsibilities.

```text
route handles HTTP
service handles AI workflow
client handles provider communication
```

## Interview Takeaways

Strong answers should mention:

- why routes should remain thin
- why an LLM client wrapper is useful
- which failures are safe to retry
- why retries need backoff and a maximum limit
- how exceptions travel through multiple function calls
- the difference between `raise` and `raise ... from ...`
- why secrets belong in runtime configuration
- why real provider tests should be separated from mocked tests
- why a temporary upstream failure commonly maps to HTTP `503`
