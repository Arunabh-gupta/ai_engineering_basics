from sqlalchemy.ext.asyncio import AsyncSession

from models.response.analysis_request_response import (
    AnalysisRequestResponse,
    PersistedAnalysisError,
    PersistedAnalysisRecord,
)
from models.response.api_response import ApiResponse, build_response
from repository.analysis_repository import get_request


async def get_analysis_by_request_id(
    session: AsyncSession,
    request_id: str,
) -> AnalysisRequestResponse | None:
    request = await get_request(session, request_id)
    if request is None:
        return None

    record = request.analysis_result_record
    return AnalysisRequestResponse(
        id=request.id,
        document_id=request.document_id,
        status=request.status,
        created_at=request.created_at,
        updated_at=request.updated_at,
        analysis_result_record=(
            PersistedAnalysisRecord(
                id=record.id,
                summary=record.summary,
                classification_category=record.classification_category,
                classification_confidence=record.classification_confidence,
                keywords=record.keywords,
                entities=record.entities,
                time_taken=record.time_taken,
            )
            if record is not None
            else None
        ),
        errors=[
            PersistedAnalysisError(
                id=error.id,
                operation=error.operation,
                message=error.message,
            )
            for error in request.errors
        ],
    )
