# Chapter 12 — Async AI Services

## Objective

Build an asynchronous AI service that performs independent LLM calls concurrently while controlling timeouts, retries, connection reuse, concurrency, and partial failures.

## 1. Synchronous versus asynchronous I/O

Synchronous code waits for an operation to finish before continuing. If an LLM request takes four seconds, the current execution path is blocked for those four seconds.

Asynchronous code can pause while waiting for network I/O and allow other ready tasks to run. This is especially useful for independent LLM calls because the work is network-bound rather than CPU-bound.

## 2. `AsyncOpenAI` and `asyncio`

`AsyncOpenAI` is the asynchronous provider client. It sends an awaitable LLM request:

```python
response = await client.chat.completions.create(...)
```

`asyncio` is Python’s coordination framework. It schedules tasks, waits for coroutines, applies timeouts, and coordinates results.

```text
AsyncOpenAI → performs the provider request
asyncio     → coordinates many asynchronous operations
```

## 3. Event-loop flow

FastAPI runs asynchronous endpoints inside an event loop:

```text
request
  → async endpoint
  → asynchronously read document
  → start three LLM tasks
  → await all results
  → return response
```

When one task is waiting for a network response, the event loop can run another task. This is concurrency, not necessarily parallel execution on multiple CPU cores.

## 4. Concurrent document analysis

The Chapter 12 service performs three independent analyses:

- summary
- entities and keywords
- document classification

```python
return await asyncio.gather(
    get_summary(text),
    get_entities_and_keywords(text),
    get_document_classification(text),
)
```

If the calls take 3, 2, and 4 seconds, sequential execution takes approximately 9 seconds, while concurrent execution takes approximately 4 seconds, ignoring overhead.

## 5. `asyncio.gather()` and partial failures

By default, an exception causes `gather()` to raise. With:

```python
return_exceptions=True
```

exceptions are returned alongside successful results. The application can then return partial analysis results and record an error for the failed operation.

## 6. File reading

The endpoint reads the uploaded document before creating LLM tasks. This ensures the LLM calls receive validated text. Using:

```python
content = await file.read()
```

allows the event loop to handle other work while waiting for file I/O.

## 7. Per-call timeouts

Each provider attempt should have a deadline:

```python
async with asyncio.timeout(timeout_seconds):
    response = await async_client.chat.completions.create(...)
```

Timeouts prevent a provider request from blocking indefinitely.

## 8. Retries

Retry only transient failures such as timeouts, connection failures, rate limits, and temporary server errors. Do not retry authentication errors, invalid requests, or malformed prompts.

Use a maximum retry count, exponential backoff, and eventually jitter:

```text
attempt 1 fails → wait 1 second
attempt 2 fails → wait 2 seconds
attempt 3 fails → stop
```

The retry loop should be outside the semaphore. The semaphore should wrap only the provider attempt so that a failed request releases its slot during backoff.

## 9. Semaphores and concurrency limits

A semaphore limits the number of concurrent provider requests:

```python
LLM_SEMAPHORE = asyncio.Semaphore(3)

async with LLM_SEMAPHORE:
    await make_llm_call()
```

Requests beyond the limit wait by default. A queue timeout can be added if the service should fail fast with a `503` or `429` response.

A normal `asyncio.Semaphore` is process-local. Multiple application workers each have their own limit.

## 10. Reusing the async client

Create one shared `AsyncOpenAI` client and reuse it. This allows connection pooling and avoids creating a new HTTP client for every request. Close it during application shutdown.

## 11. Response validation and errors

LLM text responses containing JSON should be validated with Pydantic. Manual `json.loads()` can fail if the model adds extra prose. A robust service should distinguish:

- timeout errors
- connection errors
- rate limits
- invalid provider responses
- malformed structured output

It can return partial results while recording safe error messages for failed analyses.

## Interview questions and answers

### 1. What is the difference between synchronous and asynchronous I/O?

Synchronous I/O waits for each operation to finish before continuing. Asynchronous I/O allows the current task to pause during network or file waits while the event loop runs other ready tasks.

### 2. How does the event loop execute multiple LLM calls concurrently?

The application schedules each coroutine as a task. Whenever one task reaches an `await` and waits for network I/O, the event loop can execute another ready task. The calls overlap in time even though they may run on one thread.

### 3. What is the difference between concurrency and parallelism?

Concurrency means multiple tasks make progress during overlapping periods. Parallelism means operations execute simultaneously, usually across multiple CPU cores or workers. Async LLM calls primarily use concurrency for I/O waits.

### 4. Why use `AsyncOpenAI` in an async FastAPI endpoint?

`AsyncOpenAI` returns awaitable network operations. This lets the endpoint yield control while waiting for the provider. A synchronous client would block the event-loop thread during the request.

### 5. What happens when a task inside `asyncio.gather()` raises?

Without `return_exceptions=True`, `gather()` raises the exception and does not return the normal result collection. Other tasks may already be running. With `return_exceptions=True`, exceptions are returned alongside successful values.

### 6. Why use `return_exceptions=True`?

It allows partial results. For example, summary and classification can succeed while entity extraction fails. The application can return successful values and include a safe error for the failed operation.

### 7. Why place the semaphore around the provider request rather than retry backoff?

The semaphore limits active provider requests. During backoff, the request is not using the provider, so its semaphore slot should be released for other work.

### 8. What problem does a semaphore solve?

It limits concurrent outbound requests, protecting the provider from overload and reducing rate-limit pressure. It also prevents the application from creating too many simultaneous connections.

### 9. How should timeouts and retries work together?

Each provider attempt should have its own timeout. Only transient failures should be retried, using a maximum retry count and exponential backoff. Authentication and invalid-request errors should fail immediately.

### 10. What happens if `asyncio.run()` is called inside FastAPI?

FastAPI is already running an event loop for the async request. Calling `asyncio.run()` attempts to create another loop in the same thread and raises a runtime error. Inside an async call chain, use `await` instead.

