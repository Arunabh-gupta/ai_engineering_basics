import pytest

from models.Record import Record
from redis_store import redis_service
from tests.fake_redis import FakeRedis


@pytest.fixture
def fake_redis(monkeypatch):
    client = FakeRedis()
    monkeypatch.setattr(redis_service, "redis_client", client)
    redis_service.remove_all()
    return client


@pytest.fixture
def record():
    return Record(
        document_id="doc_001",
        chunk_id="doc_001_chunk_001",
        text="A short document chunk.",
        metadata={"category": "test", "chunk_index": 1},
        embedding=[0.1, 0.2, 0.3],
    )


def test_add_and_get_returns_a_record(fake_redis, record):
    redis_service.add(record)

    result = redis_service.get(record.chunk_id)

    assert result == record
    assert result.metadata == {"category": "test", "chunk_index": 1}


def test_add_stores_json_string(fake_redis, record):
    redis_service.add(record)

    stored_value = fake_redis.get(f"chapter7:record:{record.chunk_id}")

    assert stored_value is not None
    assert '"chunk_id":"doc_001_chunk_001"' in stored_value


def test_add_overwrites_same_chunk_id(fake_redis, record):
    redis_service.add(record)
    replacement = record.model_copy(update={"text": "Updated chunk text."})

    redis_service.add(replacement)

    assert redis_service.get(record.chunk_id).text == "Updated chunk text."
    assert redis_service.count() == 1


def test_get_missing_record_returns_none(fake_redis):
    assert redis_service.get("missing_chunk") is None


def test_get_all_returns_all_records(fake_redis):
    first = Record(
        document_id="doc_001",
        chunk_id="doc_001_chunk_001",
        text="First",
        embedding=[0.1, 0.2],
    )
    second = Record(
        document_id="doc_001",
        chunk_id="doc_001_chunk_002",
        text="Second",
        embedding=[0.3, 0.4],
    )

    redis_service.add(first)
    redis_service.add(second)

    records = redis_service.get_all()

    assert {item.chunk_id for item in records} == {
        "doc_001_chunk_001",
        "doc_001_chunk_002",
    }


def test_count_returns_number_of_unique_chunks(fake_redis, record):
    redis_service.add(record)
    redis_service.add(record)

    assert redis_service.count() == 1


def test_remove_deletes_record_and_index(fake_redis, record):
    redis_service.add(record)

    redis_service.remove(record.chunk_id)

    assert redis_service.get(record.chunk_id) is None
    assert redis_service.count() == 0


def test_remove_all_deletes_every_record(fake_redis):
    for index in range(2):
        redis_service.add(
            Record(
                document_id="doc_001",
                chunk_id=f"doc_001_chunk_{index}",
                text=f"Chunk {index}",
                embedding=[0.1, 0.2],
            )
        )

    redis_service.remove_all()

    assert redis_service.get_all() == []
    assert redis_service.count() == 0
