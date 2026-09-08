from config_reader import ModelConfig
from llm_client import LLMClient, TransientLLMError
from models import AskResponse

class AIService:
    def __init__(self, client: LLMClient, config: ModelConfig):
        self.client = client
        self.config = config

    def answer(self, message: str) -> AskResponse:

    
        response = self.client.complete(message)
        
        return AskResponse(answer=response, model=self.config.model)

