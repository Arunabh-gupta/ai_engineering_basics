import os
from dataclasses import dataclass

@dataclass
class ModelConfig:
    api_key: str
    base_url: str
    embeddings_base_url: str
    model: str
    embedding_model: str
    temperature: float
    top_p: float
    max_tokens: int
    input_type: str
    encoding_format: str
    truncate: str

def get_config() -> ModelConfig:
    api_key = os.getenv("API_KEY")
    model=os.getenv("MODEL_NAME")
    embedding_model=os.getenv("EMBEDDING_MODEL_NAME")
    base_url = os.getenv("BASE_URL")
    embeddings_base_url = os.getenv("EMBEDDINGS_BASE_URL")
    temperature=os.getenv("TEMPERATURE") or 1
    top_p=os.getenv("TOP_P") or 0.95
    max_tokens=os.getenv("MAX_TOKENS") or 16384
    input_type = os.getenv("INPUT_TYPE_QUERY")
    encoding_format = os.getenv("ENCODING_FORMAT")
    truncate = os.getenv("TRUNCATE")

    if not api_key:
        raise ValueError("api key is required")
    if not model:
        raise ValueError("model name is required")
    if not embedding_model:
        raise ValueError("embedding model name is requrired")
    if not base_url:
        raise ValueError("base url is required")
    if not embeddings_base_url:
        raise ValueError("embedding base url is required")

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

    if input_type is not None and input_type != "passage" and input_type != "query":
        raise ValueError("Invalid values for input_type variable")
    
    if encoding_format is not None and encoding_format != "float" and encoding_format != "base64":
        raise ValueError("Invalid values for encoding_format variable")
    
    if truncate is not None and truncate != "NONE" and truncate != "START" and truncate != "END":
        raise ValueError("Invalid values for truncate variable")

    
    return ModelConfig(
        api_key=api_key,
        base_url=base_url,
        embeddings_base_url=embeddings_base_url,
        model=model,
        embedding_model=embedding_model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        input_type=input_type,
        encoding_format=encoding_format,
        truncate=truncate
    )