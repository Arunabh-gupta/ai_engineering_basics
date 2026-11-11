from pydantic import BaseModel, Field

class EvaluationResult(BaseModel):
    query: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    recall_k: bool = Field(default=False)
    precision_k: int = Field(default = 0)
    mean_similarity_score: float = Field(default=0.0)
