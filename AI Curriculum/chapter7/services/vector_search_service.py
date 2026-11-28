from utils.search import search
from models.SearchRequest import SearchRequest
from models.SearchResponse import SearchResponse
def vector_search(request: SearchRequest) -> SearchResponse:
    query = request.query
    top_k = request.top_k
    threshold = request.threshold
    return search(query, top_k, threshold, request.filters)
