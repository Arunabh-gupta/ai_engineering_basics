from fastapi import Depends, FastAPI, Query, UploadFile
from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse
from models.response.api_response import ApiResponse, build_response
from models.response.analysis_request_response import AnalysisRequestResponse
from models.response.analysis_request_list_response import AnalysisRequestListResponse
from app.exception_handlers import register_exception_handlers
from repository.database import get_session
from services.perform_analytics import perform_analytics
from services.manage_job import enque_job_request
from services.get_analysis import get_analysis_by_request_id
from services.list_analyses import get_analysis_requests
from sqlalchemy.ext.asyncio import AsyncSession

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting up...")
    yield
    print("Server shutting down...")

app = FastAPI(title="Chapter 14, background workder processing", lifespan=lifespan)
register_exception_handlers(app)
DOCUMENT_ANALYSIS_RESPONSES = {
    400: {"description": "Invalid or empty UTF-8 document"},
    500: {"description": "Internal analysis failure"},
}

@app.get("/health", response_model=ApiResponse[dict[str, str]])
def health() -> ApiResponse[dict[str, str]]:
    return build_response(data={"status": "ok"}, status=200, success=True)

# create a job and return the job id
@app.post("/document/analysis", response_model=ApiResponse[object], responses=DOCUMENT_ANALYSIS_RESPONSES)
async def getDocumentAnalytics(
    file: UploadFile,
    session: AsyncSession = Depends(get_session),
) -> ApiResponse[object]:
    return await enque_job_request(file, session)
        


@app.get("/analysis/{job_id}", response_model=ApiResponse[AnalysisRequestResponse])
async def get_analysis(
    job_id: str,
    session: AsyncSession = Depends(get_session),
) -> ApiResponse[AnalysisRequestResponse]:
    result = await get_analysis_by_request_id(session, job_id)
    if result is None:
        return JSONResponse(
            status_code=404,
            content=build_response(
                data={"error": f"Analysis request '{job_id}' was not found."},
                status=404,
                success=False,
            ).model_dump(mode="json"),
        )
    return build_response(data=result, status=200, success=True)


@app.get("/analysis", response_model=ApiResponse[AnalysisRequestListResponse])
async def list_analysis_requests(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    document_id: str | None = Query(default=None, min_length=1),
    session: AsyncSession = Depends(get_session),
) -> ApiResponse[AnalysisRequestListResponse]:
    return await get_analysis_requests(
        session=session,
        limit=limit,
        offset=offset,
        document_id=document_id,
    )
