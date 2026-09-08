from openai import OpenAI
from config_reader import ModelConfig

class LLMClient:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url = config.base_url,
            api_key = config.api_key,
            timeout=300.0
        )
        self.config = config

    def complete(self, prompt: str) -> str | None:
        completion = None
        try:
            completion = self.client.chat.completions.create(
                model=self.config.model,
                messages=[{"role":"user","content": prompt}],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                stream=False
            )
        except Exception as error:
            print(f"Model call failed. Error: {error}")
            return None
            

        if len(completion.choices) > 0 and completion.choices[0].message and completion.choices[0].message.content:
            model_response = completion.choices[0].message.content
        else:
            model_response = "No response from ai model"
        return model_response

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