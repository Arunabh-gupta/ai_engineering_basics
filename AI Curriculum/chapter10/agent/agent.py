from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.llm_client import llm_client
from agent.functions import ARGUMENT_MODELS, FUNCTION_MAP
from redis_store.redis_client import redis_client


MAX_ITERATIONS = 5
EXIT_COMMANDS = {"exit", "quit"}


def load_tools() -> list[dict[str, Any]]:
    """Load the provider tool schemas stored beside this module."""
    tools_path = Path(__file__).with_name("tools.json")
    with tools_path.open("r", encoding="utf-8") as file:
        tools = json.load(file)

    if not isinstance(tools, list):
        raise ValueError("tools.json must contain a list")

    tool_names = {
        tool.get("function", {}).get("name")
        for tool in tools
        if isinstance(tool, dict)
    }
    missing_functions = tool_names - FUNCTION_MAP.keys()
    if missing_functions:
        raise ValueError(f"No Python function registered for tools: {missing_functions}")

    return tools


def check_connections(tools: list[dict[str, Any]]) -> None:
    """Validate local setup before accepting user requests."""
    if not tools:
        raise RuntimeError("No tools were loaded from tools.json")

    redis_client.ping()
    if llm_client.client is None:
        raise RuntimeError("LLM client was not initialized")

    print(f"Loaded {len(tools)} tools.")
    print("Redis connection: OK")
    print("LLM client: OK")


def assistant_message_payload(message: Any) -> dict[str, Any]:
    """Convert an SDK assistant message into a Chat Completions message."""
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in message.tool_calls
        ]
    return payload


def execute_tool(tool_call: Any) -> str:
    """Validate and execute one model-requested tool call."""
    function_name = tool_call.function.name
    function = FUNCTION_MAP.get(function_name)
    argument_model = ARGUMENT_MODELS.get(function_name)

    if function is None or argument_model is None:
        return json.dumps({"error": f"Unknown tool: {function_name}"})

    try:
        raw_arguments = json.loads(tool_call.function.arguments)
        print(
            f"Tool selected: {function_name}; "
            f"argument keys: {list(raw_arguments) if isinstance(raw_arguments, dict) else 'invalid'}"
        )
        validated_arguments = argument_model.model_validate(raw_arguments)
        result = function(**validated_arguments.model_dump())
        return json.dumps({"result": result}, default=str)
    except json.JSONDecodeError as error:
        return json.dumps({"error": f"Tool arguments were not valid JSON: {error.msg}"})
    except ValidationError as error:
        return json.dumps({"error": "Invalid tool arguments", "details": error.errors()})
    except Exception as error:
        return json.dumps({"error": "Tool execution failed", "details": str(error)})


def run_turn(user_input: str, tools: list[dict[str, Any]]) -> str:
    """Run one agent turn, including any required tool-call iterations."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful tool-using agent. Use tools when they are "
                "needed, and provide a concise final answer after observing tool results. "
                "When the user includes document content after a label such as 'Text:', "
                "pass that content verbatim as the text argument to create_chunks. "
                "Do not ask the user for text that is already present in the message."
            ),
        },
        {"role": "user", "content": user_input},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        response = llm_client.client.chat.completions.create(
            model=llm_client.config.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or "The model returned an empty response."

        print(f"Agent iteration {iteration}: executing {len(message.tool_calls)} tool(s).")
        messages.append(assistant_message_payload(message))

        for tool_call in message.tool_calls:
            tool_result = execute_tool(tool_call)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

    return f"The agent stopped after reaching the {MAX_ITERATIONS}-iteration limit."


def main() -> None:
    tools = load_tools()
    check_connections(tools)

    print("Agent is ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting agent.")
            break

        if not user_input:
            continue
        if user_input.casefold() in EXIT_COMMANDS:
            print("Exiting agent.")
            break

        try:
            print(f"Agent: {run_turn(user_input, tools)}")
        except Exception as error:
            print(f"Agent error: {error}")


if __name__ == "__main__":
    main()
