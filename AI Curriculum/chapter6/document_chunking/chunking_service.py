from __future__ import annotations

from fastapi import UploadFile

from chunking import get_document_chunks as chunk_text
from models.GetChunksRequest import GetChunksRequest
from models.GetChunksResponse import GetChunksResponse


def get_document_chunks(request: GetChunksRequest) -> GetChunksResponse:
    """Build a validated response around the standalone chunking function."""
    chunks = chunk_text(
        text=request.text,
        document_id=request.document_id,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )

    return GetChunksResponse(
        document_id=request.document_id,
        chunks=chunks,
        chunk_count=len(chunks),
    )


async def get_chunks_from_upload(
    upload: UploadFile,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> GetChunksResponse:
    """Read a UTF-8 text upload and pass normalized text to the chunker."""
    file_bytes = await upload.read()
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Only UTF-8 text files are supported currently") from error

    request = GetChunksRequest(
        document_id=document_id,
        text=text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return get_document_chunks(request)
