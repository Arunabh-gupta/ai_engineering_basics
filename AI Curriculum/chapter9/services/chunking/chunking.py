"""Backward-compatible document chunk ingestion helpers."""

from models.Chunk import Chunk
from services.chunking.chunker import Chunker
from services.chunking.strategies import ChunkingStrategy, FixedSizeChunkingStrategy


def get_document_chunks(
    text: str,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
    chunking_strategy: ChunkingStrategy | None = None,
) -> list[Chunk]:
    """Chunk, embed, and store text using a supplied or default strategy.

    Pass any ``ChunkingStrategy`` instance to select or provide a strategy at
    runtime. ``chunk_size`` and ``overlap`` configure the default fixed-size
    strategy when no strategy is supplied.
    """
    strategy = chunking_strategy or FixedSizeChunkingStrategy(chunk_size, overlap)
    result = Chunker(strategy).run(text, document_id)
    return result  # type: ignore[return-value]
