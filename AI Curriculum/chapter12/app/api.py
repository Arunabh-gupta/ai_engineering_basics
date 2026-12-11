from fastapi import FastAPI, UploadFile
from contextlib import asynccontextmanager
from models.response.analysis_response_dto import AnalysisResponseDto
from services.get_analytics import get_analytics
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting up...")
    yield
    print("Server shutting down...")

app = FastAPI(title="Chapter 12 async llm calls", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/document/analytics", response_model=AnalysisResponseDto)
async def getDocumentAnalytics(
    file: UploadFile, 
) -> AnalysisResponseDto:

    return await get_analytics(file)