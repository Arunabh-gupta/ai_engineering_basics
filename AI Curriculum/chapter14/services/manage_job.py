from repository.models import JobRequest
from app.redis_client import redis_client
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import UploadFile
from repository.job_repository import create_job_request
from models.response.api_response import build_response
from models.response.job_request_response_dto import JobRequestResponse
import time
import asyncio
import os
from pathlib import Path

QUEUE = "DOC_ANALYSIS"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))

async def get_oldest_job_from_queue():
    ''' taking out the oldest job from the queue'''
    return await redis_client.dequeue(QUEUE)

async def upload_file_to_persistant_storage(file: UploadFile):
    if file is None or not file.filename:
        raise ValueError("A file is required")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    document_id = file.filename
    destination = UPLOAD_DIR / document_id
    content = await file.read()
    if not content:
        raise ValueError("The uploaded file is empty")

    await asyncio.to_thread(destination.write_bytes, content)
    return str(destination)


async def enque_job_request(file: UploadFile, session: AsyncSession):
    start_time = time.perf_counter()
    job_request = await create_job_request(session=session, document_id=file.filename)
    storage_path = await upload_file_to_persistant_storage(file)
    await redis_client.enqueue(
        QUEUE,
        {
            "job_id": job_request.id,
            "document_id": job_request.document_id,
            "storage_path": storage_path,
        },
    )

    job_response = JobRequestResponse(
        id=job_request.id,
        document_id=job_request.document_id,
        status=job_request.status,
        created_at=job_request.created_at,
        updated_at=job_request.updated_at,
    )
    
    return build_response(
        data=job_response,
        status=202,
        success=True,
        duration=time.perf_counter() - start_time
    )


