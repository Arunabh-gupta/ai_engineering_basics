from pydantic import BaseModel, Field

class Classification(BaseModel):
    category: str = Field(default="unknown")
    confidence: float = Field(default=0.0)

class EntitiesAndKeyWords(BaseModel):
    entities: list[str] = Field(default=[])
    keywords: list[str] = Field(default=[])

class AnalysisError(BaseModel):
    operation: str
    message: str

class AnalysisResponseDto(BaseModel):
    summary: str | None = Field(default="No summary available")
    entities_and_keywords: EntitiesAndKeyWords | None
    classification: Classification | None
    errors: list[AnalysisError] = Field(default_factory=list)
    time_taken: float = Field(ge=0.0, description="Total request duration in seconds")
