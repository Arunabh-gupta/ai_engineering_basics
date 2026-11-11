import json

from models.Record import Record
from redis_store.redis_client import redis_client

ALL_RECORDS_KEY = "chapter7:records"


def create_record_key(record: Record) -> str:
    return f"chapter7:record:{record.chunk_id}"


def add(record: Record) -> None: 
    redis_client.set(
        create_record_key(record),
        record.model_dump_json(),
        ex=2160,
    )
    redis_client.sadd(ALL_RECORDS_KEY, record.chunk_id)


def get(chunk_id: str) -> Record | None:
    value = redis_client.get(f"chapter7:record:{chunk_id}")
    return Record.model_validate_json(value) if value else None


def remove(chunk_id: str) -> None:
    redis_client.delete(f"chapter7:record:{chunk_id}")
    redis_client.srem(ALL_RECORDS_KEY, chunk_id)


def remove_all() -> None:
    chunk_ids = redis_client.smembers(ALL_RECORDS_KEY)
    if chunk_ids:
        redis_client.delete(*(f"chapter7:record:{chunk_id}" for chunk_id in chunk_ids))
    redis_client.delete(ALL_RECORDS_KEY)
    

def get_all() -> list[Record]:
    records: list[Record] = []
    for chunk_id in redis_client.smembers(ALL_RECORDS_KEY):
        record = get(chunk_id)
        if record is not None:
            records.append(record)
    return records


def count() -> int:
    return redis_client.scard(ALL_RECORDS_KEY)
