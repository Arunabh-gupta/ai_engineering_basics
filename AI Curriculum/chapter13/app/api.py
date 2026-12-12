from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from contextlib import asynccontextmanager
from models.response.analysis_response_dto import AnalysisResponseDto
from models.response.analysis_request_response import AnalysisRequestResponse
from models.response.analysis_request_list_response import AnalysisRequestListResponse
from repository.database import get_session
from services.get_analytics import get_analytics
from services.get_analysis import get_analysis_by_request_id
from services.list_analyses import get_analysis_requests
from sqlalchemy.ext.asyncio import AsyncSession
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting up...")
    yield
    print("Server shutting down...")

app = FastAPI(title="Chapter 13 persistent AI service", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/document/analytics", response_model=AnalysisResponseDto)
async def getDocumentAnalytics(
    file: UploadFile,
    session: AsyncSession = Depends(get_session),
) -> AnalysisResponseDto:

    return await get_analytics(file, session)


@app.get("/analysis/{request_id}", response_model=AnalysisRequestResponse)
async def get_analysis(
    request_id: str,
    session: AsyncSession = Depends(get_session),
) -> AnalysisRequestResponse:
    result = await get_analysis_by_request_id(session, request_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis request '{request_id}' was not found.",
        )
    return result


@app.get("/analysis", response_model=AnalysisRequestListResponse)
async def list_analysis_requests(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    document_id: str | None = Query(default=None, min_length=1),
    session: AsyncSession = Depends(get_session),
) -> AnalysisRequestListResponse:
    return await get_analysis_requests(
        session=session,
        limit=limit,
        offset=offset,
        document_id=document_id,
    )
