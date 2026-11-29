from models import  SearchRequest, AskResponse
from app.llm_client import llm_client
from services import vector_search_service, prompt_service
from fastapi import HTTPException

def answer(request: SearchRequest) -> AskResponse:
    results = vector_search_service.vector_search(request).results
    if results is None or len(results) == 0:
        print("Result is none")
        raise HTTPException(404, detail="No search results found for this query. LLM call not proceeded")
        
    prompt = prompt_service.build_prompt(request.query, results)
    response = llm_client.complete(prompt, response_format=AskResponse.AskResponse)
    return response

