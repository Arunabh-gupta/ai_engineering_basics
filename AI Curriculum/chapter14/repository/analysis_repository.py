from __future__ import annotations

from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from repository.models import (
    AnalysisError,
    AnalysisRecord,
    JobRequest,
)

async def create_analysis_record(
    session: AsyncSession,
    request_id: str,
    summary: str | None,
    classification_category: str | None,
    classification_confidence: float | None,
    keywords: list[str] | None = None,
    entities: list[str] | None = None,
    time_taken: float | None = None,
) -> AnalysisRecord:
    record = AnalysisRecord(
        id=str(uuid4()),
        request_id=request_id,
        summary=summary,
        classification_category=classification_category,
        classification_confidence=classification_confidence,
        keywords=keywords or [],
        entities=entities or [],
        time_taken=time_taken,
    )
    session.add(record)
    # await session.commit()
    # await session.refresh(record)
    return record


async def create_analysis_error(
    session: AsyncSession,
    request_id: str,
    operation: str,
    message: str,
) -> AnalysisError:
    error = AnalysisError(
        id=str(uuid4()),
        request_id=request_id,
        operation=operation,
        message=message,
    )
    session.add(error)
    # await session.commit()
    # await session.refresh(error)
    return error


async def get_request(
    session: AsyncSession,
    request_id: str,
) -> JobRequest | None:
    statement = (
        select(JobRequest)
        .where(JobRequest.id == request_id)
        .options(
            selectinload(JobRequest.analysis_result_record),
            selectinload(JobRequest.errors),
        )
    )
    return await session.scalar(statement)


async def list_requests(
    session: AsyncSession,
    document_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[JobRequest]:
    statement = (
        select(JobRequest)
        .order_by(JobRequest.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    if document_id is not None:
        statement = statement.where(JobRequest.document_id == document_id)

    result = await session.scalars(statement)
    return list(result)


async def count_requests(
    session: AsyncSession,
    document_id: str | None = None,
) -> int:
    statement = select(func.count()).select_from(JobRequest)
    if document_id is not None:
        statement = statement.where(JobRequest.document_id == document_id)
    return int((await session.scalar(statement)) or 0)
