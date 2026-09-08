import os
from dataclasses import dataclass

@dataclass
class ModelConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int


def get_config() -> ModelConfig:
    api_key = os.getenv("API_KEY")
    model=os.getenv("MODEL_NAME")
    base_url = os.getenv("BASE_URL")
    temperature=os.getenv("TEMPERATURE") or 1
    top_p=os.getenv("TOP_P") or 0.95
    max_tokens=os.getenv("MAX_TOKENS") or 16384

    if not api_key:
        raise ValueError("api key is required")
    if not model:
        raise ValueError("model name is required")
    if not base_url:
        raise ValueError("base url is required")

    try:
        temperature = float(temperature)
    except:
        raise TypeError("Cannot convert to float since it's non float value in temperature")
    try:
        top_p = float(top_p)
    except:
        raise TypeError("Cannot convert to float since it's non float value in top_p")
    try:
        max_tokens = int(max_tokens)
    except:
        raise TypeError("Cannot convert to int since it's non float value in max_tokens")

    if temperature < 0 or top_p > 1 or max_tokens < 0:
        raise ValueError("Invalid values for config variables")
    return ModelConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )