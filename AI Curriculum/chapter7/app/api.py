from typing import Optional

from fastapi import FastAPI, UploadFile
from contextlib import asynccontextmanager
from models.SearchRequest import SearchRequest
from models.SearchResponse import SearchResponse
from models.CreateChunksResponse import CreateChunksResponse
from models.EvaluationResult import EvaluationResult
from services.vector_search_service import vector_search
from services.chunking_service import create_chunks_from_upload
from evaluation.evaluation import get_queries_evaluation

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting up...")
    yield
    print("Server shutting down...")

app = FastAPI(title="Chapter 6 Semantic Search", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    # Search implementation will be connected after vector retrieval is complete.
    # raise HTTPException(
    #     status_code=501,
    #     detail="Semantic search has not been connected yet",
    # )
    results = vector_search(request)
    return results

@app.post("/document/chunks", response_model=CreateChunksResponse)
async def create_document_chunks(
    file: UploadFile, 
    chunk_size: Optional[int] = None,             
    overlap: Optional[int] = None       
) -> CreateChunksResponse:

    results = await create_chunks_from_upload(file, file.filename, chunk_size, overlap)
    return results

@app.post("/evaluate", response_model=list[EvaluationResult])
async def get_evaluation(
    file: UploadFile,
    top_k: int
) -> list[EvaluationResult]:
    results = await get_queries_evaluation(file, top_k)
    return results
