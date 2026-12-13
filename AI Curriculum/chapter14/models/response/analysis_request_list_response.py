from datetime import datetime

from pydantic import BaseModel, Field

from repository.models import JobRequestStatus


class AnalysisRequestSummary(BaseModel):
    id: str
    document_id: str
    status: JobRequestStatus
    created_at: datetime
    updated_at: datetime


class AnalysisRequestListResponse(BaseModel):
    items: list[AnalysisRequestSummary] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
