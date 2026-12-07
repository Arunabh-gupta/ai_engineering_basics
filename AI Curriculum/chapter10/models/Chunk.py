from pydantic import BaseModel, Field

class Chunk(BaseModel):
    document_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    chunk_index: int
    chunk_text: str = Field(default="")
