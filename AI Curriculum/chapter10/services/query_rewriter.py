from __future__ import annotations

from app.llm_client import llm_client
from models.QueryRewriteResponse import QueryRewriteResponse


REWRITE_SYSTEM_PROMPT = """You rewrite search queries for a semantic retrieval system.

Rules:
- Preserve the user's original meaning.
- Do not answer the question.
- Do not invent names, events, or facts.
- Return at most three useful search queries.
- Include the original query or a minimally changed version.
- Make conversational or ambiguous wording standalone when possible.
- Expand important synonyms only when this does not change the meaning.
"""


def rewrite_query(query: str, conversation_context: str | None = None) -> list[str]:
    """Return retrieval-oriented variants of a user query."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        raise ValueError("query cannot be empty")

    context = conversation_context.strip() if conversation_context else "No previous conversation context."
    prompt = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Conversation context:\n{context}\n\n"
                f"User query:\n{cleaned_query}\n\n"
                "Return the best retrieval queries."
            ),
        },
    ]

    response = llm_client.complete(prompt, response_format=QueryRewriteResponse)
    if not isinstance(response, QueryRewriteResponse):
        raise RuntimeError("Query rewrite model returned an invalid response")

    queries: list[str] = []
    for rewritten_query in response.queries:
        normalized_query = rewritten_query.strip()
        if normalized_query and normalized_query not in queries:
            queries.append(normalized_query)

    if cleaned_query not in queries:
        queries.insert(0, cleaned_query)

    return queries[:3]
