from models.SearchResponse import SearchResult
from abc import ABC, abstractmethod

class ContextFormatter(ABC):
    @abstractmethod
    def context_formatter(chunks: list[SearchResult], max_chars: int, include_ids: bool):
        pass

    