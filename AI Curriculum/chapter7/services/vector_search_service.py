from utils.search import search
from models.SearchRequest import SearchRequest
from models.SearchResponse import SearchResponse
def vector_search(request: SearchRequest) -> SearchResponse:
    query = request.query
    top_k = request.top_k
    threshold = request.threshold
    print(f"inside vector_search_service, vector_search()")
    return search(query, top_k, threshold)
