# Chapter 4 - Tool Calling

## Goal

Learn how an application lets a model select a registered function, validates the arguments, executes the function, and uses the result to produce a final response.

## Core Flow

```text
user request
    ↓
model selects a tool and proposes arguments
    ↓
application validates the tool and arguments
    ↓
application executes the function
    ↓
application sends the result back to the model
    ↓
model produces the final response
```

The model proposes an action. The application remains responsible for execution, permissions, secrets, and error handling.

## Manual Tool Calling

In the manual approach, the prompt asks the model to return JSON containing a tool name and arguments.

```text
model response
    ↓
json.loads()
    ↓
Pydantic validation
    ↓
tool registry lookup
    ↓
function execution
```

The response is still ordinary model text, so parsing and validation are required.

## Provider-Native Tool Calling

Provider-native calling uses the API's dedicated tool definitions and structured tool-call fields.

The provider does not execute local Python functions. It returns a structured request such as:

```json
{
  "name": "add",
  "arguments": {"a": 5, "b": 3}
}
```

The application still validates the arguments, executes `add`, and sends the result back using the provider's tool-result message format.

The main advantage is that the application does not need to rely on a prompt asking for a precisely formatted JSON response.

## Tool Registry

A registry maps model-visible tool names to approved application functions:

```python
TOOL_REGISTRY = {
    "add": add,
    "get_order_status": get_order_status,
}
```

Use an allowlist. Never let the model provide an arbitrary Python function name or execute arbitrary code.

## Argument Validation

Validation should happen after tool selection and before execution.

Pydantic can check:

- required fields
- types
- allowed values
- numeric ranges
- malformed or missing arguments

Top-level validation answers: "Is this a valid tool decision?"

Tool-specific validation answers: "Are these arguments valid for this function?"

## Error Handling

Handle errors at separate stages:

- invalid JSON or malformed provider response
- unknown or disallowed tool
- invalid tool arguments
- function execution failure
- external service failure
- final model response failure

Return safe, structured errors. For example, an unknown order should produce an explicit `order not found` result rather than an uncaught `KeyError`.

## Tool Results

The raw tool result is application data. Sending it back to the model allows the model to explain it in natural language and connect it to the original request.

For critical facts, preserve the tool result and avoid allowing the model to invent or alter values.

## Security Principles

- expose only approved tools
- validate every argument
- apply authentication and authorization outside the model
- use least-privilege credentials
- require confirmation for destructive actions
- redact secrets and sensitive data from logs
- protect against prompt injection and data exfiltration
- log tool selection, validation, execution status, latency, and errors

## Chapter 4 Takeaway

Tool calling is an application-controlled loop. The model can recommend a tool call, but the application decides whether it is valid and safe, executes it, and controls what result is returned.

```text
model proposes
application validates
application executes
model explains
```

## Interview Takeaways

Strong answers should mention:

- the model should not directly execute local functions
- tool names need allowlisting
- arguments need schema validation after tool selection
- `"none"` is an explicit no-tool decision when supported by the schema
- provider-native calling structures the tool call but does not execute the function
- tool errors should be handled and represented safely
- prompt injection can cause unauthorized tool use
- logs should include request IDs, tools, redacted arguments, latency, status, and errors
