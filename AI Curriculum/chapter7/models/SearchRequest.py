from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, strip_whitespace=True)
    top_k: int = Field(default=3, ge=1, le=20)
    threshold: float = Field(default=0.0, ge=-1.0, le=1.0)
    filters: dict[str, str] = Field(default_factory=dict)
