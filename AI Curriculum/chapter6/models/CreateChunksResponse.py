from pydantic import BaseModel, Field

from models.Chunk import Chunk


class CreateChunksResponse(BaseModel):
    document_id: str = Field(min_length=1)
    chunks: list[Chunk] = Field(default_factory=list)
    chunk_count: int = Field(ge=0)
