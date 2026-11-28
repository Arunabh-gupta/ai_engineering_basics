from typing import Any

from pydantic import BaseModel, Field


class Record(BaseModel):
    document_id: str
    chunk_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(min_length=1)
