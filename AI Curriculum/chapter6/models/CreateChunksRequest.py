from pydantic import BaseModel, Field, model_validator


class CreateChunksRequest(BaseModel):
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_size: int = Field(default=1200, ge=1)
    overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self
