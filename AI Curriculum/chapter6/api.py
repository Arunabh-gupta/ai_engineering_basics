from typing import Optional

from fastapi import FastAPI, UploadFile
from contextlib import asynccontextmanager
from models.SearchRequest import SearchRequest
from models.SearchResponse import SearchResponse
from models.CreateChunksResponse import CreateChunksResponse
from models.EvaluationResult import EvaluationResult
from embedding_client import embedding_client
from pathlib import Path
import json
from embedding_service import build_embeddings
from vector_store import set_store, all_records
from services.vector_search_service import vector_search
from services.chunking_service import create_chunks_from_upload
from evaluation.evaluation import get_queries_evaluation
DOCUMENTS_PATH = Path(__file__).resolve().parent / "documents.json"

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting up... initializing resources")
    
    document_data = None
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as file:
        document_data = json.load(file)
    try:
        set_store(build_embeddings(document_data, embedding_client))
    except Exception as err:
        raise Exception(f"Something went wrong in building embeddings")
    yield

    print("Server shutting down... cleaning up resourses")
    set_store([])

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
