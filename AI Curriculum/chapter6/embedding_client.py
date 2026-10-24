from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError
from config_reader import ModelConfig
import time

class EmbeddingClient:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=30.0
        )
        self.config = config

    def get_embeddings(self, input_text: list[str]) -> list[float]:
        try:
            response = self.client.embeddings.create(
                model=self.config.embedding_model,
                input=input_text,
                encoding_format=self.config.encoding_format,
                extra_body={
                    "input_type": self.config.input_type,
                    "truncate": self.config.truncate
                }
            )
        except Exception as err: 
            raise Exception(f"Something went wrong in calling the LLM. Error: {err}")

        embedding = response.data[0].embedding
        return embedding