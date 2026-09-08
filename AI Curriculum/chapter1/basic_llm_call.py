from openai import OpenAI
from dotenv import load_dotenv
from config_reader import ModelConfig, get_config
from llm_client import LLMClient

def main() -> None:
    load_dotenv()
    config = None
    try:
        config = get_config()
    except Exception as err:
        print(f"Something went wrong in loading configs. Error: {err}")
        return
    prompt = input("Enter your prompt here: ")

    client = LLMClient(config)
    response = client.complete(prompt)
    if response:
        print(response)
    
if __name__ == "__main__":
    main()
