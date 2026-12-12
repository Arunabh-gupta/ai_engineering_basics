from openai import OpenAI, AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError
from dotenv import load_dotenv
from app.config_reader import get_config, ModelConfig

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
        self.async_client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=30.0
        )
        self.config = config

# creating a LLM Client to be used everywhere
load_dotenv()
config = None
try:
    config = get_config()
except Exception as err:
    raise RuntimeError(f"Something went wrong in loading configs: {err}") from err
    
llm_client = LLMClient(config)