from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from ai_service import AIService
from config_reader import get_config
from llm_client import LLMClient
from models import AskRequest, AskResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    config = get_config()
    app.state.ai_service = AIService(LLMClient(config), config)
    yield


app = FastAPI(title="Chapter 5 AI Service", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return app.state.ai_service.answer(request.message)
    except Exception as error:
        raise HTTPException(status_code=502, detail="AI service request failed") from error

