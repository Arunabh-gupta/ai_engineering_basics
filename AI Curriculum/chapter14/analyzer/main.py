''' Background worker to pull jobs from redis queue and execute analysis '''
from app.redis_client import redis_client
from services.manage_job import get_oldest_job_from_queue
from services.perform_analytics import perform_analytics
from fastapi import UploadFile
from repository.database import SessionFactory
from repository.job_repository import update_request_status
from repository.models import JobRequestStatus
from pathlib import Path
import asyncio
import os
import logging

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))
logger = logging.getLogger("chapter14.worker")


def configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

async def fetch_file_from_persistant_storage(document_id: str) -> UploadFile:
    path = UPLOAD_DIR / Path(document_id).name
    if not path.is_file():
        logger.error("Document was not found: document_id=%s path=%s", document_id, path)
        raise FileNotFoundError(f"Document not found: {document_id}")

    file_handle = await asyncio.to_thread(path.open, "rb")
    logger.info("Loaded document: document_id=%s path=%s", document_id, path)
    return UploadFile(file=file_handle, filename=path.name)

async def main():
    logger.info("Worker started; queue=%s upload_dir=%s", "DOC_ANALYSIS", UPLOAD_DIR)
    while True:
        job_request = await get_oldest_job_from_queue()
        if job_request is None:
            logger.debug("No job received before queue timeout")
            continue

        job_id = job_request["job_id"]
        document_id = job_request["document_id"]
        logger.info("Received job: job_id=%s document_id=%s", job_id, document_id)
        file = None
        async with SessionFactory() as session:
            try:
                await update_request_status(
                    session, job_id, JobRequestStatus.RUNNING
                )
                await session.commit()
                logger.info("Job marked RUNNING: job_id=%s", job_id)
                file = await fetch_file_from_persistant_storage(document_id)
                await perform_analytics(job_id, file, session)
                logger.info("Job analytics completed: job_id=%s", job_id)
            except Exception as error:
                await session.rollback()
                logger.exception("Job failed: job_id=%s", job_id)
                try:
                    await update_request_status(
                        session, job_id, JobRequestStatus.FAILED
                    )
                    await session.commit()
                    logger.info("Job marked FAILED: job_id=%s", job_id)
                except Exception:
                    await session.rollback()
                    logger.exception("Could not persist FAILED status: job_id=%s", job_id)
            finally:
                if file is not None:
                    await file.close()
                    logger.debug("Closed document file: job_id=%s", job_id)


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())


