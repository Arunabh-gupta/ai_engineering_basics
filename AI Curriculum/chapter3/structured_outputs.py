from pydantic import BaseModel, ValidationError
from typing import Literal
from dotenv import load_dotenv
from config_reader import get_config
from llm_client import LLMClient 
import json
class SupportClassification(BaseModel):
    urgency: Literal["low", "medium", "high"]
    reason: str
    requires_human_review: bool

class MessageCategory(BaseModel):
    category: Literal["billing", "technical", "account", "general"]
    summary: str

def classification_prompt(
        message: str,
        role: str,
        labels: dict[str, str],
        output_format: str,
) -> str:
    label_lines = "\n".join(
        f"- {label}: {description}"
        for label, description in labels.items()
    )
    return f"""
        You are {role}.

        Classify the message into one of these labels:

        {label_lines}

        Return your answer in this format:

        {output_format}
        Do not include anything else other than this output format

        Message:
        {message}
        """
def support_classification_prompt(txt: str) -> str:
    prompt = classification_prompt(
        role="customer support triage assistant",
        labels={
            "low": "general question, no immediate impact",
            "medium": "issue affects usage but has a workaround",
            "high": "user is blocked, money is involved, or there is time pressure"
        },
        output_format="""
        Respond only with a valid json object matching this schema
        {
            "urgency": "low | medium | high",
            "reason": "one short sentence",
            "requires_human_review": true
        }
        """,
        message=txt
    )
    return prompt

def message_category_prompt(txt: str) -> str:
    prompt = classification_prompt(
        role="message categorising assisstant",
        labels={
            "billing": "all the billing related messages and queries",
            "technical": "anything related to the technical stuff",
            "account": "any messages related to the user account and account status",
            "general": "all the other messages should be categorised in this field"
        },
        output_format="""
        Respond only with a valid json object matching this schema
        {
            "category": "billing | technical | account | general",
            "summary": "summary of that message"
        }
        """,
        message=txt
    )
    return prompt
def main() -> None:
    load_dotenv()
    config = None
    try:
        config = get_config()
    except Exception as err:
        print(f"Something went wrong in loading configs. Error: {err}")
        return
    inp = input("Enter your task here: ")
    _support_classification_prompt = support_classification_prompt(inp)
    _message_category_prompt = message_category_prompt(inp)
    client = LLMClient(config)

    response1 = client.complete(_support_classification_prompt)
    if response1:
        print("=== _support_classification_prompt Prompt ===")
        # print(response1)
        try:
            _json = json.loads(response1)
            print("=== This is the loaded json ===")
            print(_json)
            try:
                supportClassification = SupportClassification.model_validate(_json)
                print("Validation successful: ",supportClassification)
            except ValidationError as e:
                print("Validation failed. Raw model response: ", response1)
                for error in e.errors():
                    field = " -> ".join(str(loc) for loc in error["loc"])
                    message = error["msg"]
                    print(f"Field '{field}': {message}")
        except json.JSONDecodeError as e:
            print("Json decoding failed. Error: ", e)
            print("This is the raw response: ", response1)
        
        
        # print("=== Evaluation of Basic Prompt ===")
        # print(evaluate_response(_basic_prompt, response1))
        print("====================")

    response2 = client.complete(_message_category_prompt)
    if response2:
        print("=== _message_category_prompt Prompt ===")
        # print(response1)
        try:
            _json = json.loads(response2)
            print("=== This is the loaded json ===")
            print(_json)
            try:
                messageCategory = MessageCategory.model_validate(_json)
                print("Validation successful: ",messageCategory)
            except ValidationError as e:
                print("Validation failed. Raw model response: ", response2)
                for error in e.errors():
                    field = " -> ".join(str(loc) for loc in error["loc"])
                    message = error["msg"]
                    print(f"Field '{field}': {message}")
        except json.JSONDecodeError as e:
            print("Json decoding failed. Error: ", e)
            print("This is the raw response: ", response2)
        
        
        # print("=== Evaluation of Basic Prompt ===")
        # print(evaluate_response(_basic_prompt, response1))
        print("====================")

    
if __name__ == "__main__":
    main()
