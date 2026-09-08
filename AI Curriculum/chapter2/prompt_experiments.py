from dotenv import load_dotenv
from config_reader import get_config
from llm_client import LLMClient 


def basic_prompt(text: str) -> str:
    prompt = f"Classify the urgency of this message: {text}"
    return prompt

def structured_prompt(text: str) -> str:
    prompt = f"""
    You are a customer support triage assistant.

    Classify the urgency of the customer message into one of these labels:

    - low: general question, no immediate impact
    - medium: issue affects usage but has a workaround
    - high: user is blocked, money is involved, or there is time pressure

    Return your answer in this format:

    Urgency: <low | medium | high>
    Reason: <one short sentence>

    Customer message:
    {text}

    """
    return prompt

def few_shot_prompt(text: str) -> str:
    prompt = f"""
    You are a customer support triage assistant.

    Classify the urgency as low, medium, or high.

    Examples:

    Customer message:
    How do I change my profile picture?

    Urgency: low
    Reason: This is a general account question with no blocking issue.

    Customer message:
    My export feature is failing, but I can still view my reports online.

    Urgency: medium
    Reason: A feature is broken, but the user still has a workaround.

    Customer message:
    Our entire team cannot log in and we have a board meeting in one hour.

    Urgency: high
    Reason: Multiple users are blocked and there is immediate time pressure.

    Now classify this message:

    Customer message:
    {text}

    Return:

    Urgency: <low | medium | high>
    Reason: <one short sentence>

    """
    return prompt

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

        Message:
        {message}
        """
def evaluate_response(task, response):
    response_lower = response.lower()

    return {
        'contains "Urgency:"': "urgency:" in response_lower,
        'contains "Reason:"': "reason:" in response_lower,
        "uses low/medium/high": any(
            level in response_lower
            for level in ["low", "medium", "high"]
        )
    }
def main() -> None:
    load_dotenv()
    config = None
    try:
        config = get_config()
    except Exception as err:
        print(f"Something went wrong in loading configs. Error: {err}")
        return
    inp = input("Enter your task here: ")
    _basic_prompt = basic_prompt(inp)
    _structured_prompt = structured_prompt(inp)
    _few_shot_prompt = few_shot_prompt(inp)
    _template_prompt = classification_prompt(
        message=inp,
        role="a customer support triage assistant",
        labels={
            "low": "general question, no immediate impact",
            "medium": "issue affects usage but has a workaround",
            "high": "user is blocked, money is involved, or there is time pressure",
        },
        output_format="Urgency: <low | medium | high>\nReason: <one short sentence>",
    )
    client = LLMClient(config)

    response1 = client.complete(_basic_prompt)
    if response1:
        print("=== Basic Prompt ===")
        print(response1)
        print("=== Evaluation of Basic Prompt ===")
        print(evaluate_response(_basic_prompt, response1))
        print("====================")

    response2 = client.complete(_structured_prompt)
    if response2:
        print("=== Structured Prompt ===")
        print(response2)
        print("=== Evaluation of Structured Prompt ===")
        print(evaluate_response(_structured_prompt, response2))
        print("====================")

    response3 = client.complete(_few_shot_prompt)
    if response3:
        print("=== Few Shot Prompt ===")
        print(response3)
        print("=== Evaluation of few shot Prompt ===")
        print(evaluate_response(_few_shot_prompt, response3))
        print("====================")

    response4 = client.complete(_template_prompt)
    if response4:
        print("=== Template Prompt ===")
        print(response4)
        print("=== Evaluation of Template Prompt ===")
        print(evaluate_response(_template_prompt, response4))
        print("====================")

if __name__ == "__main__":
    main()
