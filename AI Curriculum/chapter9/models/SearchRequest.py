from pydantic import BaseModel, ConfigDict, Field

class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    threshold: float = Field(default=0.0, ge=-1.0, le=1.0)
    
