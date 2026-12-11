# Chapter 10 — Agents

## Objective

Understand and implement the core agent loop without hiding it behind an agent framework. The application should let the model choose from approved tools, validate the arguments, execute the selected Python function, return the result to the model, and stop safely with a final answer.

## 1. What is an agent?

An agent is an LLM-driven control loop. The model observes the user request and available tool results, decides what action to take, and continues until it can provide a final answer or must stop.

An ordinary LLM call looks like:

```text
input → model → answer
```

An agent looks like:

```text
input
  → model decision
  → tool execution
  → observation
  → model decision
  → final answer
```

The model does not execute Python functions directly. The application executes tools after validating the model’s request.

## 2. Tool definitions and implementations

A tool has two separate parts:

1. A schema sent to the model, describing the tool name, purpose, and arguments.
2. A Python implementation stored in the application.

Example tool schema:

```json
{
  "type": "function",
  "function": {
    "name": "calculate",
    "description": "Perform basic arithmetic.",
    "parameters": {
      "type": "object",
      "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer"},
        "sign": {"type": "string"}
      },
      "required": ["a", "b", "sign"],
      "additionalProperties": false
    }
  }
}
```

The schema guides the model but does not replace server-side validation.

## 3. Function and argument maps

The application maps model-selected names to approved functions:

```python
FUNCTION_MAP = {
    "calculate": calculate,
    "search_documents": search_documents,
}
```

A separate argument-model map connects each tool to its Pydantic model:

```python
ARGUMENT_MODELS = {
    "calculate": CalculateArguments,
    "search_documents": SearchArguments,
}
```

This prevents the model from selecting arbitrary Python functions.

## 4. Tool-call conversation protocol

With Chat Completions, the conversation uses these messages:

```text
user message
→ assistant tool call
→ tool result
→ assistant final answer
```

The assistant tool-call message records what the model requested. The tool message records what the application actually returned.

The `tool_call_id` connects the result to the exact request:

```python
{
    "role": "tool",
    "tool_call_id": "call_123",
    "content": "{\"result\": 8}"
}
```

The available `tools` list describes capabilities. The `messages` list records the conversation and tool observations. They have different responsibilities.

## 5. The agent loop

The Chapter 10 loop is:

```text
user input
  → send messages and tools to the model
  → if final content exists, return it
  → if tool calls exist, validate them
  → execute approved functions
  → append assistant tool call and tool results
  → call the model again
```

The loop has a maximum iteration count to prevent infinite tool calls.

## 6. Argument validation

Model-generated JSON is untrusted input. The application should:

1. Parse the JSON.
2. Verify that the tool exists in `FUNCTION_MAP`.
3. Find the corresponding Pydantic argument model.
4. Validate required fields, types, ranges, and cross-field rules.
5. Execute the function only after validation succeeds.

Invalid arguments should become a structured tool error, not an unchecked function call.

## 7. Roles in the conversation

- `system`: application instructions and behavior rules.
- `user`: the user’s request.
- `assistant`: model-generated content or tool requests.
- `tool`: results produced by the application after executing a tool.

The assistant tool-call message must appear before its matching tool result. Replacing it with a system message breaks the tool-call protocol.

## 8. Startup checks and operational safety

Before accepting input, the agent checks that:

- `tools.json` is readable and contains a list.
- Every declared tool has a registered Python function.
- Redis responds to `PING`.
- The LLM client is initialized.

Tools should use allowlisted document IDs or data rather than arbitrary filesystem paths. Logs should not contain API keys or unnecessarily large document contents.

## 9. Agent state

The current implementation preserves state across tool iterations within one request. Each new interactive query currently starts a new message list.

A persistent conversation would keep one `messages` list outside `run_turn()` and append later user messages to it. That introduces additional concerns:

- history size and token limits
- conversation reset
- separate state per user or session
- summarization or trimming

## 10. Stopping conditions

An agent should stop when:

- the model returns a final answer
- the maximum iteration count is reached
- a non-retryable tool error occurs
- the user exits the interactive session

Stopping conditions are essential for predictable cost and latency.

## 11. Main lessons

- The model chooses actions; the application executes them.
- Tool schemas guide the model but server-side validation remains mandatory.
- Tool results must be returned using the correct API message protocol.
- The agent loop is an orchestration pattern, not magic model behavior.
- A deterministic workflow is often preferable when the steps are known in advance.

