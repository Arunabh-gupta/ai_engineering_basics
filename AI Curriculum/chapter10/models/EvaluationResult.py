from pydantic import BaseModel, Field

from models.SourceReference import SourceReference


class EvaluationResult(BaseModel):
    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str | None = None
    expected_sources: list[SourceReference] = Field(default_factory=list)
    retrieved_sources: list[SourceReference] = Field(default_factory=list)
    matched_sources: list[SourceReference] = Field(default_factory=list)
    retrieval_status: str
    precision_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_similarity_score: float = 0.0
