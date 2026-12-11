# Chapter 12 — Async AI Services

## Objective

Build an asynchronous AI service that performs independent LLM or external API calls concurrently while controlling timeouts, connection reuse, failures, and concurrency limits.

Chapter 11 is intentionally skipped for now. Its workflow-versus-agent comparison will be revisited when it becomes useful for system design.

## Problem statement

Build a document-analysis service that receives a document and performs multiple independent analyses:

- summarize the document
- extract important entities or keywords
- classify the document

The service should run these independent operations concurrently instead of waiting for each one sequentially.

## Tasks

### Step 1 — Define the service contract

Create request and response models for the document and the analysis results.

### Step 2 — Create async LLM client methods

Implement asynchronous LLM calls using an async HTTP/SDK client. Do not block the event loop with synchronous calls.

### Step 3 — Implement the sequential baseline

Run the analyses one after another and measure total latency.

### Step 4 — Implement concurrent execution

Use `asyncio.gather` or task groups for independent operations. Measure the latency improvement.

### Step 5 — Add per-call timeouts

Ensure a slow provider call cannot block the entire request indefinitely.

### Step 6 — Handle partial failures

Decide whether one failed analysis should fail the entire request or return a partial result with an error for that analysis.

### Step 7 — Reuse HTTP connections

Create and reuse an async client instead of opening a new connection for every request.

### Step 8 — Add concurrency limits

Use a semaphore or equivalent mechanism to prevent too many simultaneous provider calls.

### Step 9 — Add retries carefully

Retry only transient failures such as timeouts, rate limits, and temporary provider errors. Do not retry validation or authentication errors.

### Step 10 — Add tests

Test concurrency, timeout behavior, partial failures, retries, and concurrency limits using mocked async clients.

### Step 11 — Run with Docker

Run the service in Docker and inspect logs for timing, failures, and request behavior.

### Step 12 — Review

Compare sequential and concurrent latency, write interview answers, create Chapter 12 notes, and request a final review and rating.

