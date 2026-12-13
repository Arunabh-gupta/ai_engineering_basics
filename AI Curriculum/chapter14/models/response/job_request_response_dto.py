from datetime import datetime

from pydantic import BaseModel

from repository.models import JobRequestStatus


class JobRequestResponse(BaseModel):
    id: str
    document_id: str
    status: JobRequestStatus
    created_at: datetime
    updated_at: datetime
