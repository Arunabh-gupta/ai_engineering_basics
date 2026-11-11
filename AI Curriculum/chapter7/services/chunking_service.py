from __future__ import annotations

from fastapi import UploadFile

from utils.chunking import get_document_chunks as chunk_text
from models.CreateChunksRequest import CreateChunksRequest
from models.CreateChunksResponse import CreateChunksResponse


def create_document_chunks(request: CreateChunksRequest) -> CreateChunksResponse:
    """Build a validated response around the standalone chunking function."""
    chunks = chunk_text(
        text=request.text,
        document_id=request.document_id,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )

    return CreateChunksResponse(
        document_id=request.document_id,
        chunks=chunks,
        chunk_count=len(chunks),
    )


async def create_chunks_from_upload(
    upload: UploadFile,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> CreateChunksResponse:
    """Read a UTF-8 text upload and pass normalized text to the chunker."""
    file_bytes = await upload.read()
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Only UTF-8 text files are supported currently") from error

    request = CreateChunksRequest(
        document_id=document_id,
        text=text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return create_document_chunks(request)
