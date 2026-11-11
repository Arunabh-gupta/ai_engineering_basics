from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError
from app.config_reader import ModelConfig
import time
from dotenv import load_dotenv
from app.config_reader import get_config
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

# creating a client object to be used everywhere
load_dotenv()
config = None
try:
    config = get_config()
except Exception as err:
    print(f"Something went wrong in loading configs. Error: {err}")
    

embedding_client = EmbeddingClient(config)