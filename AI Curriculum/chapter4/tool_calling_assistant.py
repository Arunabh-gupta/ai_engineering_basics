from pydantic import BaseModel, ValidationError, Field
from typing import Literal, Any
from dotenv import load_dotenv
from config_reader import get_config
from llm_client import LLMClient 
import json

ORDERS = {
    "ORD-1001": {"status": "shipped", "eta": "2026-09-08"},
    "ORD-1002": {"status": "processing", "eta": "2026-09-10"},
}

def add(a: float, b: float) -> float:
    return a+b

def calculate_discount_amount(price: float, discount_percent: float) -> float:
    return price * discount_percent * 0.01

def get_order_status(order_id: str) -> dict:
    return ORDERS.get(order_id, {"error": "order not found"})


class AddArgs(BaseModel):
    a: float
    b: float


class DiscountArgs(BaseModel):
    price: float = Field(gt=0)
    discount_percent: float = Field(ge=0, le=100)


class OrderStatusArgs(BaseModel):
    order_id: str
def arguments_type_check(tool_name: str, arguments: dict) -> dict:
    if tool_name == "add":
        model = AddArgs.model_validate(arguments)
    elif tool_name == "calculate_discount_amount":
        model = DiscountArgs.model_validate(arguments)
    elif tool_name == "get_order_status":
        model = OrderStatusArgs.model_validate(arguments)
    else:
        raise ValueError(f"Unknown tool: {tool_name}")

    return model.model_dump()
    

def get_tool_result(tool_name: str, argument: dict[str, Any]) -> Any:
    # if (tool_name == "add"):
    #     return add(**argument)
    # if (tool_name == "calculate_discount_amount"):
    #     return calculate_discount_amount(**argument)
    # if (tool_name == "get_order_status"):
    #     return get_order_status(**argument)
    return TOOL_REGISTRY[tool_name](**argument)
    
TOOLS = [
    {
        "name": "add",
        "description": "Add two numbers.",
        "parameters": {
            "a": "first number",
            "b": "second number",
        },
    },
    {
        "name": "calculate_discount_amount",
        "description": "calculate discount using the discount percentage",
        "parameters": {
            "price": "original price",
            "discount_percent": "provided discount percentage",
        },
    },
    {
        "name": "get_order_status",
        "description": "returns the status of any order",
        "parameters": {
            "order_id": "order id of any order",
        },
    },
]
TOOL_REGISTRY = {
    "add": add,
    "calculate_discount_amount": calculate_discount_amount,
    "get_order_status": get_order_status,
}
def classification_prompt(
        request: str,
        role: str,
        output_format: str,
        tools: str
) -> str:

    return f"""
        You are {role}.
        Look at the user request and choose a tool from the available tools that fits the user request
        Request: {request}
        ToolList: {tools}

        Return the response in the following format and do not add or remove any fields. 
        If no tool fits, return "none" as tool_name and {{}} as arguments.
        Response: {output_format} 
        """


class ToolDecision(BaseModel):
    tool_name: Literal["add", "calculate_discount_amount", "get_order_status", "none"]
    arguments: dict

def main() -> None:
    load_dotenv()
    config = None
    try:
        config = get_config()
    except Exception as err:
        print(f"Something went wrong in loading configs. Error: {err}")
        return

    client = LLMClient(config)
    inp = input("Enter your request here: ")
    _get_tool_prompt = classification_prompt(
        request=inp,
        role="General tool selection ai model",
        output_format="""
        Respond only with a valid json object matching this schema:
        {{
            "tool_name": "tool_name_here",
            "arguments": {{
                "<parameter_name>": <value>
            }}
        }}
        """,
        tools=json.dumps(TOOLS)
    )

    get_tool_response = client.complete(_get_tool_prompt)
    if get_tool_response:
        try:
            tool_json = json.loads(get_tool_response)
            try:
                tool_decision = ToolDecision.model_validate(tool_json)
                print("Validation successful: ",tool_decision)
                if tool_json["tool_name"] != "none" :
                    tool_arguments = tool_json["arguments"]
                    validated_arguments = arguments_type_check(tool_json["tool_name"], tool_arguments)
                    result = get_tool_result(tool_name=tool_json["tool_name"], argument=validated_arguments)
                    final_prompt = f"Use the result: {result} for the user request: {inp} and provide a human readable response."
                    final_response = client.complete(final_prompt)
                    if final_response:
                        print("==== Final Response ====")
                        print(final_response)
                else:
                    print("No tool found")
                
            except ValidationError as e:
                print("Validation failed. Raw model response: ", get_tool_response)
                for error in e.errors():
                    field = " -> ".join(str(loc) for loc in error["loc"])
                    message = error["msg"]
                    print(f"Field '{field}': {message}")
            except ValueError as e:
                print(f"Wrong argument data types. Error: {e}")
            
        except json.JSONDecodeError as e:
            print("Json decoding failed. Error: ", e)
            print("This is the raw response: ", get_tool_response)
    print("======================")

if __name__ == "__main__":
    main()