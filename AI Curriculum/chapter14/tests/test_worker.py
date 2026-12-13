import asyncio

from app import redis_client as redis_module
from analyzer import main as worker


def test_worker_reads_file_from_shared_upload_volume(tmp_path, monkeypatch):
    path = tmp_path / "document.txt"
    path.write_text("Darcy is a character in the document.", encoding="utf-8")
    monkeypatch.setattr(worker, "UPLOAD_DIR", tmp_path)

    async def scenario():
        uploaded = await worker.fetch_file_from_persistant_storage("document.txt")
        try:
            assert await uploaded.read() == b"Darcy is a character in the document."
            assert uploaded.filename == "document.txt"
        finally:
            await uploaded.close()

    asyncio.run(scenario())


def test_worker_raises_when_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "UPLOAD_DIR", tmp_path)

    async def scenario():
        try:
            await worker.fetch_file_from_persistant_storage("missing.txt")
        except FileNotFoundError as error:
            assert "missing.txt" in str(error)
        else:
            raise AssertionError("Expected FileNotFoundError")

    asyncio.run(scenario())
