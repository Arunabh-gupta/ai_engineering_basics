from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArguments(StrictArguments):
    pass


class HoroscopeArguments(StrictArguments):
    sign: str = Field(min_length=1)


class CalculateArguments(StrictArguments):
    a: int
    b: int
    sign: str

    @field_validator("sign")
    @classmethod
    def validate_operator(cls, value: str) -> str:
        if value not in {"+", "-", "*", "/", "%"}:
            raise ValueError("Unsupported operator")
        return value


class SearchArguments(StrictArguments):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    threshold: float = Field(default=0.0, ge=-1.0, le=1.0)


class CreateChunksArguments(StrictArguments):
    text: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    chunk_size: int = Field(default=1200, ge=1)
    overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class EvaluateArguments(StrictArguments):
    questions: list[dict[str, Any]] = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
