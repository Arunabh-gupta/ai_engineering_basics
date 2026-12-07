from openai import OpenAI
import json
from llm_client import llm_client

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_horoscope",
            "description": "Get today's horoscope for an astrological sign.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sign": {"type": "string"}
                },
                "required": ["sign"],
                "additionalProperties": False
            }
        }
    }
]
def get_horoscope(sign):
    return f"{sign}: Next Tuesday you will befriend a baby otter."


# Create a running input list we will add to over time
messages = [{"role": "user", "content": "What is my horoscope? I am an Aquarius."}]

# 2. Prompt the model with tools defined
response = llm_client.client.chat.completions.create(
    model=llm_client.config.model,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

# Save function call outputs for subsequent requests
message = response.choices[0].message

messages.append({
    "role": "assistant",
    "content": message.content,
    "tool_calls": [
        {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }
        for tool_call in (message.tool_calls or [])
    ],
})

for tool_call in message.tool_calls:
    if tool_call.type == "function_call":
        if tool_call.name == "get_horoscope":
            # 3. Execute the function logic for get_horoscope
            sign = json.loads(tool_call.function.arguments)["sign"]
            horoscope = get_horoscope(sign)

            # 4. Provide function call results to the model
            messages.append(
                {
                    "type": "function_call_output",
                    "tool_call_id": tool_call.id,
                    "output": horoscope,
                }
            )

response = llm_client.client.chat.completions.create(
    model=llm_client.config.model,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
