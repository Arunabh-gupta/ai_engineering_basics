from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    text: str
    category: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult] = Field(default_factory=list)

