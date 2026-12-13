import asyncio
from datetime import datetime, timezone
from io import BytesIO

from fastapi import UploadFile

from services import manage_job
from repository.models import JobRequestStatus


def make_upload(content=b"Elizabeth lives at Longbourn."):
    return UploadFile(file=BytesIO(content), filename="document.txt")


def test_upload_file_is_saved_to_persistent_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(manage_job, "UPLOAD_DIR", tmp_path)

    path = asyncio.run(
        manage_job.upload_file_to_persistant_storage(make_upload())
    )

    assert path == str(tmp_path / "document.txt")
    assert (tmp_path / "document.txt").read_bytes() == b"Elizabeth lives at Longbourn."


def test_enqueue_job_persists_file_and_enqueues_small_payload(monkeypatch, tmp_path):
    monkeypatch.setattr(manage_job, "UPLOAD_DIR", tmp_path)
    captured = {}

    class Job:
        id = "job-123"
        document_id = "document.txt"
        status = JobRequestStatus.QUEUED
        created_at = datetime.now(timezone.utc)
        updated_at = created_at

    async def create_job_request(session, document_id):
        return Job()

    async def enqueue(queue_name, payload):
        captured["queue_name"] = queue_name
        captured["payload"] = payload

    monkeypatch.setattr(manage_job, "create_job_request", create_job_request)
    monkeypatch.setattr(manage_job.redis_client, "enqueue", enqueue)

    response = asyncio.run(
        manage_job.enque_job_request(make_upload(), object())
    )

    assert response.meta.status == 202
    assert response.meta.success is True
    assert captured["queue_name"] == manage_job.QUEUE
    assert captured["payload"]["job_id"] == "job-123"
    assert captured["payload"]["document_id"] == "document.txt"
    assert (tmp_path / "document.txt").exists()
