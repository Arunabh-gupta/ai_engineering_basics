from main import build_embeddings
from config_reader import get_config
import pytest

# Add tests for:
# - empty document text
# - embedding type and dimension
# - failed API calls
# - missing configuration
# - document-to-embedding storage
# - consistent vector dimensions
class FakeEmbeddingClient:
    def get_embeddings(self, input_text):
        assert len(input_text) == 1
        return [0.1, 0.2, 0.3]

class FakeEmbeddingClientFail:
    def get_embeddings(self, input_text):
        assert len(input_text) == 1
        raise Exception("Api call failed")


def test_build_embeddings_stores_document_and_vector():
    documents = [
        {
            "id": "doc_001",
            "title": "Password Reset",
            "text": "Reset your password from account settings.",
            "category": "account",
        }
    ]

    result = build_embeddings(documents, FakeEmbeddingClient())

    assert len(result) == 1
    assert result[0]["id"] == "doc_001"
    assert result[0]["embedding"] == [0.1, 0.2, 0.3]


def test_empty_text_is_skipped():
    documents = [
        {
            "id": "doc_001",
            "title": "Empty",
            "text": "",
            "category": "unknown",
        }
    ]

    result = build_embeddings(documents, FakeEmbeddingClient())

    assert result == []

def test_embedding_type_and_dimension():
    documents = [
            {
                "id": "doc_001",
                "title": "Password Reset",
                "text": "Reset your password from account settings.",
                "category": "account",
            }
        ]
    
    result = build_embeddings(documents, FakeEmbeddingClient()) 
    assert len(result) == 1
    assert len(result[0]["embedding"]) == 3
    assert isinstance(result[0]["embedding"], list) == True

def test_failed_api_call():
    documents = [
            {
                "id": "doc_001",
                "title": "Password Reset",
                "text": "Reset your password from account settings.",
                "category": "account",
            }
        ]
    with pytest.raises(Exception, match="Api call failed"):
        build_embeddings(documents, FakeEmbeddingClientFail())

def test_missing_config(monkeypatch):
    monkeypatch.setattr("os.environ", {})
    with pytest.raises((ValueError, TypeError)):
        get_config()

def test_document_to_embedding_storage():
    documents = [
        {
            "id": "doc_001",
            "title": "Password Reset",
            "text": "Reset your password from account settings.",
            "category": "account",
        },
        {
            "id": "doc_002",
            "title": "Username reset",
            "text": "Reset your username from account settings.",
            "category": "account",
        }
    ]

    documents_with_embeddings = build_embeddings(documents, FakeEmbeddingClient())
    for document in documents_with_embeddings:
        assert document["embedding"] != None

    
def test_consistent_vector_dimensions():
    documents = [
        {
            "id": "doc_001",
            "title": "Password Reset",
            "text": "Reset your password from account settings.",
            "category": "account",
        },
        {
            "id": "doc_002",
            "title": "Username reset",
            "text": "Reset your username from account settings.",
            "category": "account",
        }
    ]

    documents_with_embeddings = build_embeddings(documents, FakeEmbeddingClient())
    dimension = None
    for document in documents_with_embeddings:
        assert document["embedding"] != None
        if dimension == None:
            dimension = len(document["embedding"])
        else:
            assert len(document["embedding"]) == dimension