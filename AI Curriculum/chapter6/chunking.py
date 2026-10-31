from __future__ import annotations

from models.Chunk import Chunk


def get_document_chunks(
    text: str,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[Chunk]:
    """Split text into fixed-size overlapping chunks."""
    if not text or not text.strip():
        raise ValueError("text cannot be empty")
    if not document_id or not document_id.strip():
        raise ValueError("document_id cannot be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    normalized_text = text.strip()
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        chunk_text = normalized_text[start:end].strip()

        if chunk_text:
            chunks.append(
                Chunk(
                    document_id=document_id,
                    chunk_id=f"{document_id}_chunk_{chunk_index}",
                    chunk_index=chunk_index,
                    chunk_text=chunk_text,
                )
            )
            chunk_index += 1

        if end == len(normalized_text):
            break
        start += step

    return chunks
