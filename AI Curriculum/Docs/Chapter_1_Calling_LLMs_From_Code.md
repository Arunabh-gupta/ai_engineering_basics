# Chapter 1 — Calling LLMs From Code

## Goal

Learn how an application calls an LLM through an API, handles configuration and failures, streams output, and wraps model access behind reusable code.

By the end of this chapter, the basic shape should feel clear:

```text
load config
        ↓
create model client
        ↓
send messages
        ↓
receive response or stream chunks
        ↓
handle errors cleanly
```

## Core Mental Model

The LLM is not inside the application.

The application sends an HTTP request to a model provider through an SDK. The SDK handles request formatting, authentication headers, response parsing, and streaming mechanics.

The application is responsible for:

- building the input messages
- choosing model parameters
- passing secrets safely
- handling provider/API failures
- validating the response shape
- deciding what to show or store

## Basic API Call

A non-streaming call waits for the full model response:

```text
request
        ↓
wait while model generates
        ↓
receive full response object
```

Typical request fields:

- `model`: the model identifier
- `messages`: conversation context
- `temperature`: controls randomness
- `top_p`: nucleus sampling limit
- `max_tokens`: maximum output length
- `stream=False`: return the complete response at once

The usual response shape is:

```text
completion
        ↓
choices[0]
        ↓
message
        ↓
content
```

Important defensive check:

```text
Does choices exist?
Does choices[0].message exist?
Does message.content exist?
```

Do not assume every external API response has the shape you expect.

## Messages and Roles

The `messages` list represents the conversation sent to the model.

Common roles:

- `system`: high-level behavior or constraints
- `user`: user request
- `assistant`: prior assistant response

Example:

```python
messages = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Explain Docker images."},
]
```

For Chapter 1, a single user message is enough.

## Streaming

Streaming returns an iterator over chunks instead of one complete response object.

Non-streaming:

```text
request → wait → full response
```

Streaming:

```text
request → chunk → chunk → chunk → done
```

When `stream=True`, the returned object is conceptually a live iterator connected to an open HTTP response.

It does not already contain all chunks.

The loop:

```python
for chunk in completion:
    ...
```

waits for the next chunk. If the provider is slow, the loop pauses until:

- the next chunk arrives
- the stream ends normally
- a timeout/error occurs

Streaming chunk shape is usually:

```text
chunk
        ↓
choices[0]
        ↓
delta
        ↓
content
```

Use:

```python
print(content, end="", flush=True)
```

Why:

- `end=""` avoids a newline after every chunk
- `flush=True` forces immediate terminal output

Some streamed chunks contain no normal text. They may contain metadata, finish information, or provider-specific fields. Skip chunks without content.

## Error Handling

There are different failure phases.

### 1. Configuration Errors

These happen before the API call.

Examples:

- missing API key
- missing model name
- invalid temperature value
- invalid token limit

Handle these in `main()` before creating/calling the model client.

### 2. Request Startup Errors

These happen when starting the API request.

Examples:

- invalid API key
- bad base URL
- model not found
- provider unavailable
- rate limit
- timeout before stream starts

Handle these around the model API call.

### 3. Streaming Errors

These happen while consuming chunks.

Examples:

- network drops halfway
- timeout while waiting for next chunk
- malformed streamed event
- provider closes connection unexpectedly

For streaming, partial output may already be printed. A clean CLI should print a newline and an interruption message.

## Config Reader

A config reader centralizes environment variable handling.

Its responsibility:

```text
read env vars
        ↓
apply defaults
        ↓
validate required values
        ↓
convert strings into correct types
        ↓
return a clean config object
```

Benefits:

- keeps `model_call` focused on model behavior
- avoids scattered `os.getenv()` calls
- makes testing easier
- gives one place for config validation

For Chapter 1, a `dataclass` is enough:

```python
@dataclass
class ModelConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int
```

Use `ValueError` for invalid environment values like:

```text
TEMPERATURE=abc
```

The expected type is still a string from the environment. The value is invalid because it cannot be converted.

## Reusable LLM Client

The wrapper owns model behavior.

Example responsibilities:

```text
LLMClient
        ↓
create provider SDK client
        ↓
complete(prompt)
        ↓
stream(prompt)
```

This prevents duplicated API logic in every script.

Entrypoint files should stay thin.

Thin entrypoint responsibilities:

```text
load env
        ↓
read config
        ↓
read user input
        ↓
create LLMClient
        ↓
call complete() or stream()
```

Rule of thumb:

```text
Entrypoint = wiring
Wrapper = behavior
```

## Docker

Docker packages the script and dependencies into an image.

For per-chapter images, each chapter can have its own:

```text
Dockerfile
.dockerignore
requirements.txt
```

The shared `.env` can stay outside the chapter folder and be passed at runtime:

```bash
docker run --rm -it --env-file ../.env ai-curriculum-chapter1
```

Secrets should not be copied into images.

Use `.dockerignore` to prevent accidental build-context leaks:

```text
.env
.venv
__pycache__
*.pyc
```

Dockerfile responsibility:

```text
build the image
```

Docker run responsibility:

```text
start a container from the image
pass runtime configuration
```

## Dockerfile vs Docker Compose

Dockerfile answers:

```text
How do I package this application?
```

Docker Compose answers:

```text
How do I run this application and its dependencies together?
```

For Chapter 1, a Dockerfile is enough.

Compose becomes more useful later when the app needs:

- FastAPI service
- PostgreSQL
- queue
- worker
- local service networking

## Chapter 1 Review Checklist

The implementation should have:

- config loaded from environment variables
- no hardcoded secrets
- a config object
- non-streaming model call
- streaming model call
- basic API error handling
- empty response handling
- thin entrypoint scripts
- reusable `LLMClient`
- Dockerfile for Chapter 1
- `.dockerignore`
- per-chapter `requirements.txt`

## Interview Questions

1. Why should API keys come from environment variables?
2. What is the difference between non-streaming and streaming model calls?
3. What does `stream=True` change about the returned object?
4. Why can some streamed chunks have no content?
5. Why is `flush=True` useful in CLI streaming?
6. What failures can happen before an API request starts?
7. What failures can happen while consuming a stream?
8. Why is a config reader better than scattered `os.getenv()` calls?
9. What is the role of a thin entrypoint?
10. Why should secrets be passed at container runtime instead of image build time?

## Key Takeaway

Calling an LLM from code is not only about sending a prompt.

The real engineering skill is building a clean boundary around the model call:

```text
configuration
        +
request construction
        +
response parsing
        +
stream handling
        +
failure handling
        +
safe runtime setup
```
