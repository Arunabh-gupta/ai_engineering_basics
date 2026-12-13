from sqlalchemy.ext.asyncio import AsyncSession

from models.response.analysis_request_list_response import (
    AnalysisRequestListResponse,
    AnalysisRequestSummary,
)
from models.response.api_response import ApiResponse, build_response
from repository.analysis_repository import count_requests, list_requests


async def get_analysis_requests(
    session: AsyncSession,
    limit: int,
    offset: int,
    document_id: str | None = None,
) -> ApiResponse[AnalysisRequestListResponse]:
    requests = await list_requests(
        session=session,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )
    total = await count_requests(session, document_id=document_id)

    result = AnalysisRequestListResponse(
        items=[
            AnalysisRequestSummary(
                id=request.id,
                document_id=request.document_id,
                status=request.status,
                created_at=request.created_at,
                updated_at=request.updated_at,
            )
            for request in requests
        ],
        total=total,
        limit=limit,
        offset=offset,
    )
    return build_response(result, status=200, success=True)
