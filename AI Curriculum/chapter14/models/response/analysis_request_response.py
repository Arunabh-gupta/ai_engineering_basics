from datetime import datetime

from pydantic import BaseModel, Field

from repository.models import JobRequestStatus


class PersistedAnalysisError(BaseModel):
    id: str
    operation: str
    message: str


class PersistedAnalysisRecord(BaseModel):
    id: str
    summary: str | None = None
    classification_category: str | None = None
    classification_confidence: float | None = None
    keywords: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    time_taken: float | None = None


class AnalysisRequestResponse(BaseModel):
    id: str
    document_id: str
    status: JobRequestStatus
    created_at: datetime
    updated_at: datetime
    analysis_result_record: PersistedAnalysisRecord | None = None
    errors: list[PersistedAnalysisError] = Field(default_factory=list)
