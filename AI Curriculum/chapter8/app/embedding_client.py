from openai import OpenAI
from app.config_reader import ModelConfig
from dotenv import load_dotenv
from app.config_reader import get_config
class EmbeddingClient:
    def __init__(self, config: ModelConfig):
        self.client = OpenAI(
            base_url=config.embeddings_base_url,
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
            raise RuntimeError("Failed to fetch embedding from the embedding provider") from err

        embedding = response.data[0].embedding
        return embedding

# creating a client object to be used everywhere
load_dotenv()
config = None
try:
    config = get_config()
except Exception as err:
    raise RuntimeError(f"Something went wrong in loading configs: {err}") from err
    

embedding_client = EmbeddingClient(config)
