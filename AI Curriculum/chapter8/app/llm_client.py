from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError
from models.AskResponse import AskResponse
from dotenv import load_dotenv
from app.config_reader import get_config, ModelConfig

import time
class TransientLLMError(Exception):
    """Raised when an API error occurs that is safe to retry (timeouts, 5xx, rate limits)."""
    pass
class LLMClient:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url = config.base_url,
            api_key = config.api_key,
            timeout=30.0
        )
        self.config = config

    def complete(self, prompt: list[dict]) -> str | None:
        completion = None

        max_retries = 3
        backoff = 1
        for attempt in range(1, max_retries+1):

            try:
                completion = self.client.chat.completions.parse(
                    model=self.config.model,
                    messages=prompt,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    max_tokens=self.config.max_tokens,
                    response_format=AskResponse
                )
                if len(completion.choices) > 0 and completion.choices[0].message and completion.choices[0].message.content:
                    model_response = completion.choices[0].message.content
                else:
                    model_response = "No response from ai model"
                return model_response
            
            except (APIConnectionError, APITimeoutError, RateLimitError) as err:
                print(f"Attempt {attempt} failed ({err}). Retrying...")
                if attempt == max_retries:
                    print("Max retries reached. Exiting...")
                    raise TransientLLMError(f"LLM is currently unavailable: {err}")
                    # return None
                time.sleep(backoff)
                backoff *= 2
            except Exception:
                raise


    def stream(self, prompt: str) -> None:
        try:
            completion = self.client.chat.completions.create(
                model=self.config.model,
                messages=[{"role":"user","content": prompt}],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                stream=True
            )
            try:
                for chunk in completion:
                    if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        print(chunk.choices[0].delta.content, end="", flush=True)
            except Exception as error:
                print(f"Something went wrong while getting response from ai model. Error: {error}")
                return

            print()
        except Exception as error:
            print(f"Model call failed. Error: {error}")
            return


# creating a LLM Client to be used everywhere
load_dotenv()
config = None
try:
    config = get_config()
except Exception as err:
    raise RuntimeError(f"Something went wrong in loading configs: {err}") from err
    
llm_client = LLMClient(config)