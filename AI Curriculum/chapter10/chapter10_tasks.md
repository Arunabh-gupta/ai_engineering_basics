# Chapter 10 — Agents

## Objective

Build and understand a simple tool-using agent by implementing the agent loop explicitly: let the model select a tool, validate and execute that tool in the application, feed the result back as an observation, and stop safely when the task is complete.

Build a simple tool-using agent without hiding the core control loop behind a framework.

## Tasks

### Step 1 — Define the agent goal

Choose a small problem that requires tools, such as answering questions using a calculator, weather lookup, or document search tool.

### Step 2 — Define tool contracts

Create schemas for tool names, descriptions, arguments, and structured results.

### Step 3 — Implement tools

Start with two or three deterministic Python tools. Each tool should validate its inputs and return a predictable result.

### Step 4 — Send tools to the model

Describe the available tools using the provider’s tool-calling format. The model should choose a tool and produce arguments rather than executing code itself.

### Step 5 — Implement the agent loop

Build the explicit loop:

```text
user request
    ↓
LLM chooses a tool
    ↓
application validates and executes the tool
    ↓
tool result becomes an observation
    ↓
LLM decides whether to continue or answer
```

### Step 6 — Handle tool arguments safely

Validate model-generated arguments with Pydantic. Reject unknown tools, malformed arguments, and unsafe values.

### Step 7 — Track state

Store the conversation messages, tool calls, tool results, and iteration count explicitly.

### Step 8 — Add stopping conditions

Stop when the model returns a final answer, when the maximum iteration count is reached, or when a non-retryable error occurs.

### Step 9 — Handle failures

Distinguish invalid tool arguments, tool execution failures, model failures, timeouts, and exceeded iteration limits.

### Step 10 — Add tests

Test tool selection, argument validation, successful execution, tool failure, multiple iterations, invalid tools, and maximum-iteration stopping.

### Step 11 — Add logging

Log the agent state transitions without logging secrets or unnecessarily large prompts.

### Step 12 — Review

Run the agent in Docker, answer the interview questions, and request a final review and rating.

