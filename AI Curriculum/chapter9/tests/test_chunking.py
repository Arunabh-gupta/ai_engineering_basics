import json

from services.chunking.chunking import get_document_chunks


def test_chunk_ingestion_saves_chunks_and_embeddings(
    fake_redis, mocked_embedding_client
):
    chunks = get_document_chunks(
        "alpha passage. beta passage.",
        document_id="doc_001",
        chunk_size=12,
        overlap=0,
    )

    stored_records = json.loads(fake_redis.get("DOCUMENT_CHUNKS"))
    assert len(chunks) == len(stored_records) == 3
    assert all(len(record["embedding"]) == 2 for record in stored_records)
    assert stored_records[0]["chunk"]["document_id"] == "doc_001"


def test_chunk_ingestion_reuses_cached_chunks_for_duplicate_ids(
    fake_redis, mocked_embedding_client
):
    first = get_document_chunks("alpha passage", "doc_duplicate", chunk_size=30, overlap=0)
    initial_embedding_call_count = len(mocked_embedding_client.calls)

    second = get_document_chunks("alpha passage", "doc_duplicate", chunk_size=30, overlap=0)

    assert first == second
    assert len(json.loads(fake_redis.get("DOCUMENT_CHUNKS"))) == 1
    assert len(mocked_embedding_client.calls) == initial_embedding_call_count
