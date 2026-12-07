from .base import ChunkingStrategy, validate_size_and_overlap


class FixedSizeChunkingStrategy(ChunkingStrategy):
    def __init__(self, chunk_size: int = 1200, overlap: int = 150):
        validate_size_and_overlap(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap
        return [
            piece.strip()
            for start in range(0, len(text), step)
            if (piece := text[start : start + self.chunk_size].strip())
        ]
