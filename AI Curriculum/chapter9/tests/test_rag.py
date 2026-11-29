from fastapi import HTTPException

from models.AskResponse import AskResponse
from models.SearchRequest import SearchRequest
from models.SearchResponse import SearchResponse, SearchResult
from models.SourceReference import SourceReference
from services import ai_service, prompt_service
from services.ContextFormatter.SimpleFormatter import SimpleFormatter


def sample_results() -> list[SearchResult]:
    return [
        SearchResult(
            document_id="doc-1",
            chunk_id="chunk-1",
            title="Example title",
            text="  Relevant passage about the topic.  ",
            category="example",
            score=0.875,
        ),
        SearchResult(
            document_id="doc-2",
            chunk_id="chunk-2",
            title="Second title",
            text="Another relevant passage.",
            category="example",
            score=0.625,
        ),
    ]


def test_search_request_applies_defaults_and_rejects_invalid_values():
    request = SearchRequest(query="explain this")

    assert request.query == "explain this"
    assert request.top_k == 3
    assert request.threshold == 0.0

    for payload in (
        {"query": "   "},
        {"query": "question", "top_k": 0},
        {"query": "question", "top_k": 21},
        {"query": "question", "threshold": 1.1},
    ):
        try:
            SearchRequest(**payload)
        except ValueError:
            continue
        raise AssertionError(f"Expected validation failure for {payload}")


def test_search_request_strips_surrounding_whitespace():
    request = SearchRequest(query="  explain this  ")
    assert request.query == "explain this"


def test_context_formatter_includes_source_ids_scores_and_respects_limit():
    formatter = SimpleFormatter()
    results = sample_results()

    formatted = formatter.context_formatter(results, max_chars=1000, include_ids=True)

    assert "[1]" in formatted
    assert "Doc ID: doc-1" in formatted
    assert "Chunk ID: chunk-1" in formatted
    assert "Score: 0.875" in formatted
    assert "Relevant passage about the topic." in formatted
    assert "[2]" in formatted

    truncated = formatter.context_formatter(results, max_chars=10, include_ids=True)
    assert truncated == "No relevant context available."
    assert formatter.context_formatter([], include_ids=True) == "No relevant context available."


def test_prompt_is_grounded_and_contains_question_and_retrieved_context():
    prompt = prompt_service.build_prompt("What is the topic?", sample_results())

    assert prompt[0]["role"] == "system"
    assert "ONLY the provided context" in prompt[0]["content"]
    assert "context does not contain enough information" in prompt[0]["content"]
    assert prompt[1]["role"] == "user"
    assert "<context>" in prompt[1]["content"]
    assert "chunk-1" in prompt[1]["content"]
    assert "What is the topic?" in prompt[1]["content"]


def test_answer_passes_retrieved_context_to_llm(monkeypatch):
    results = sample_results()
    expected = AskResponse(
        answer="The context says this is the topic. [1]",
        sources=[SourceReference(document_id="doc-1", chunk_id="chunk-1", score=0.875)],
    )
    captured = {}

    monkeypatch.setattr(
        ai_service.vector_search_service,
        "vector_search",
        lambda request: SearchResponse(query=request.query, results=results),
    )

    def fake_complete(prompt, response_format=None):
        captured["prompt"] = prompt
        captured["response_format"] = response_format
        return expected

    monkeypatch.setattr(ai_service.llm_client, "complete", fake_complete)

    actual = ai_service.answer(SearchRequest(query="What is the topic?", top_k=2))

    assert actual == expected
    assert captured["response_format"] is AskResponse
    assert "chunk-1" in captured["prompt"][1]["content"]


def test_answer_does_not_call_llm_when_no_relevant_results(monkeypatch):
    monkeypatch.setattr(
        ai_service.vector_search_service,
        "vector_search",
        lambda request: SearchResponse(query=request.query, results=[]),
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM must not be called without retrieved context")

    monkeypatch.setattr(ai_service.llm_client, "complete", fail_if_called)

    try:
        ai_service.answer(SearchRequest(query="unknown topic"))
    except HTTPException as error:
        assert error.status_code == 404
        assert "No search results found" in error.detail
    else:
        raise AssertionError("Expected a 404 for empty retrieval results")


def test_ask_response_model_keeps_sources_and_float_scores():
    expected = AskResponse(
        answer="A grounded answer. [1]",
        sources=[SourceReference(document_id="doc-1", chunk_id="chunk-1", score=0.875)],
    )
    dumped = expected.model_dump()

    assert dumped["answer"] == "A grounded answer. [1]"
    assert dumped["sources"] == [
        {"document_id": "doc-1", "chunk_id": "chunk-1", "score": 0.875}
    ]
    assert isinstance(dumped["sources"][0]["score"], float)


def test_ai_service_returns_no_context_error(monkeypatch):
    monkeypatch.setattr(
        ai_service.vector_search_service,
        "vector_search",
        lambda request: SearchResponse(query=request.query, results=[]),
    )

    try:
        ai_service.answer(SearchRequest(query="unknown topic"))
    except HTTPException as error:
        assert error.status_code == 404
        assert "No search results found" in error.detail
    else:
        raise AssertionError("Expected a 404 for empty retrieval results")
