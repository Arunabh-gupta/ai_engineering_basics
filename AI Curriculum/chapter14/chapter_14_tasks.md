Chapter 14 has no implementation yet, so we’ll build it from scratch.

## Chapter 14 — Background Jobs and Queues

### Objective

Build an asynchronous document-analysis system where FastAPI accepts a request quickly, places a job in Redis, and a separate worker performs the long-running LLM analysis.

```text
Client
  ↓
FastAPI
  ↓
Redis queue
  ↓
Worker
  ↓
LLM analysis
  ↓
PostgreSQL result
```

### Step 1 — Define job models

Create models for:

- Job creation request
- Job ID
- Job status
- Job result
- Job error

Use statuses such as:

```text
QUEUED
RUNNING
COMPLETED
FAILED
RETRYING
```

### Step 2 — Create the job API

Add:

```text
POST /analysis
GET  /analysis/{job_id}
```

`POST /analysis` should:

1. Accept the document or document reference.
2. Create a database request.
3. Add a job to Redis.
4. Immediately return the `job_id`.

The API should not wait for the LLM calls.

### Step 3 — Set up Redis with Docker Compose

Add a Redis service:

```text
api
worker
postgres
redis
```

Redis will act as the queue and temporary job transport.

### Step 4 — Implement queue operations

Create functions to:

- Enqueue a job
- Dequeue a job
- Mark a job as processing
- Retry a job
- Remove or acknowledge a completed job

A queue is a data structure holding work that must be processed later.

### Step 5 — Build the worker

Create a separate worker entry point.

The worker should:

1. Wait for a job.
2. Read the job ID.
3. Mark the database request as `RUNNING`.
4. Load the document or required input.
5. Call the Chapter 12 analysis service.
6. Save the result in PostgreSQL.
7. Mark the job as `COMPLETED` or `FAILED`.

### Step 6 — Add retryable work

Retry failures such as:

- LLM timeout
- Temporary provider errors
- Redis connection errors
- Temporary database connection errors

Do not retry permanent errors such as:

- Invalid document
- Invalid request payload
- Unsupported file type

Track:

```text
attempt_count
last_error
next_retry_at
```

### Step 7 — Make retries safe

Ensure that retrying a job does not create duplicate results.

Use:

- A stable `job_id`
- Idempotent result updates
- Status checks
- A unique constraint on the analysis request

Idempotent means running the same operation multiple times produces the same final result.

### Step 8 — Connect the worker to Chapter 13

Reuse:

- PostgreSQL models
- Request statuses
- Repository methods
- Analysis result persistence
- Error persistence

The main change is that the worker, rather than the API request handler, runs `get_analytics`.

### Step 9 — Add worker logging

Log:

- Job ID
- Attempt number
- Start time
- End time
- Status changes
- Failure reason
- Retry decision

Avoid logging document contents or API keys.

### Step 10 — Run everything with Docker Compose

Run:

```text
API container
Worker container
Redis container
PostgreSQL container
```

The API and worker should share:

- Redis connection settings
- PostgreSQL connection settings
- Application configuration

### Step 11 — Test the full flow

Verify:

1. `POST /analysis` returns quickly.
2. A job appears in Redis.
3. The worker consumes it.
4. PostgreSQL status changes from `QUEUED` to `RUNNING`.
5. The result is eventually saved.
6. `GET /analysis/{job_id}` returns the result.
7. Failed jobs retry correctly.
8. Permanently invalid jobs become `FAILED`.

We’ll begin with Steps 1–3: models, the job endpoint, and Docker Compose services.