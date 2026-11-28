from models import  SearchRequest
from app.llm_client import llm_client
from services import vector_search_service, prompt_service

def answer(request: SearchRequest):
    results = vector_search_service.vector_search(request).results
    prompt = prompt_service.build_prompt(request.query, results)
    response = llm_client.complete(prompt)
    return response

