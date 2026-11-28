import json

import pytest
from fastapi import HTTPException

from utils.search import search


def test_threshold_filtering_excludes_below_threshold(
    fake_redis, mocked_embedding_client, seed_search_records
):
    result = search("alpha query", top_k=10, threshold=0.9)

    assert [item.document_id for item in result.results] == ["doc_alpha"]


def test_search_ranking_returns_highest_similarity_first(
    fake_redis, mocked_embedding_client, seed_search_records
):
    result = search("alpha query", top_k=3, threshold=-1.0)

    assert [item.document_id for item in result.results] == [
        "doc_alpha",
        "doc_mixed",
        "doc_beta",
    ]
    assert result.results[0].score > result.results[1].score > result.results[2].score


def test_metadata_filtering_matches_document_id(
    fake_redis, mocked_embedding_client, seed_search_records
):
    result = search(
        "alpha query", top_k=3, threshold=-1.0, filters={"document_id": "doc_beta"}
    )

    assert [item.document_id for item in result.results] == ["doc_beta"]


def test_empty_redis_store_returns_404(fake_redis, mocked_embedding_client):
    with pytest.raises(HTTPException) as exc_info:
        search("alpha query")

    assert exc_info.value.status_code == 404


def test_dimension_mismatch_is_reported(fake_redis, mocked_embedding_client):
    fake_redis.set(
        "DOCUMENT_CHUNKS",
        json.dumps(
            [
                {
                    "chunk": {
                        "document_id": "doc_short",
                        "chunk_id": "chunk_short",
                        "chunk_index": 0,
                        "chunk_text": "short vector",
                    },
                    "embedding": [1.0],
                }
            ]
        ),
    )

    with pytest.raises(ValueError, match="same dimensions"):
        search("alpha query")
