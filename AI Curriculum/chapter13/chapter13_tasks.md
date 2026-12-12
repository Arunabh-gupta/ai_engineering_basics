# Chapter 13 — Persistence for AI Applications

## Objective

Build a persistent AI service using PostgreSQL so that conversations, messages, document metadata, job state, retrieval metadata, and AI outputs survive process restarts and can be queried reliably.

## Problem statement

Extend the Chapter 12 document-analysis service with persistent storage. Store each analysis request, its status, the uploaded document metadata, the generated outputs, and any errors in PostgreSQL.

## Tasks

### Step 1 — Design the database schema

Define tables for documents, analysis requests or jobs, analysis results, and errors. Add IDs, timestamps, status fields, and relationships.

### Step 2 — Run PostgreSQL with Docker Compose

Add a PostgreSQL service with a named volume, credentials from environment variables, and a health check.

### Step 3 — Configure database access

Create a database configuration module and connection/session management. Keep credentials outside source code.

### Step 4 — Add migrations

Create a repeatable way to create and update the schema. Do not rely on manually modifying a running database.

### Step 5 — Persist uploaded document metadata

Store filename, content type, size, document ID, creation time, and processing status. Avoid storing large document content in the metadata table.

### Step 6 — Persist analysis requests

Create a record before starting LLM work. Track states such as `pending`, `running`, `completed`, and `failed`.

### Step 7 — Persist analysis outputs

Store the summary, entities, classification, timing, provider metadata, and safe error information.

### Step 8 — Add retrieval metadata

Store which chunks, scores, query, and retrieval parameters contributed to an AI response.

### Step 9 — Add API endpoints

Implement endpoints to create an analysis request, retrieve its result, and list previous analyses.

### Step 10 — Handle transactions and failures

Ensure status and result updates are atomic where necessary. Decide what happens when the LLM succeeds but persistence fails, or persistence succeeds before the LLM fails.

### Step 11 — Add tests

Test repository operations, status transitions, transaction rollback, duplicate records, missing records, and API behavior using a test database or isolated container.

### Step 12 — Review

Run the API and PostgreSQL through Docker Compose, verify data survives API restarts, write interview answers, create Chapter 13 notes, and request a final review and rating.

