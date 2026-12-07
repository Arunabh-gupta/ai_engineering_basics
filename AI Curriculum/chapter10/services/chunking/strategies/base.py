from abc import ABC, abstractmethod


class ChunkingStrategy(ABC):
    """Interface for converting text into overlapping text chunks."""

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """Split text into non-empty chunks."""


def validate_size_and_overlap(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
