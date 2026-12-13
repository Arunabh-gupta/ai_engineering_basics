from __future__ import annotations

from uuid import uuid4
from sqlalchemy.ext.asyncio import AsyncSession
from repository.models import (
    AnalysisError,
    AnalysisRecord,
    JobRequest,
    JobRequestStatus,
)
from datetime import datetime, timezone

async def create_job_request(
    session: AsyncSession,
    document_id: str,
    status: JobRequestStatus = JobRequestStatus.QUEUED,
) -> JobRequest:
    request = JobRequest(
        id=str(uuid4()),
        document_id=document_id,
        status=status,
    )
    session.add(request)
    await session.commit()
    await session.refresh(request)
    return request



async def update_request_status(
    session: AsyncSession,
    request_id: str,
    status: JobRequestStatus,
) -> JobRequest | None:
    request = await session.get(JobRequest, request_id)
    if request is None:
        return None

    request.status = status
    request.updated_at = datetime.now(timezone.utc)
    return request


async def get_job_request(
    session: AsyncSession,
    request_id: str,
) -> JobRequest | None:
    return await session.get(JobRequest, request_id)
