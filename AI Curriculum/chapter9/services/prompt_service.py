from services.ContextFormatter.SimpleFormatter import simple_formatter
from models.SearchResponse import SearchResult


SYSTEM_PROMPT = """Answer the user's question using ONLY the provided context.
If the context does not contain enough information, state that clearly.
Cite sources inline using bracketed numbers like [1] or [2]."""

def build_prompt(query: str, results: list[SearchResult]) -> list[dict[str, str]]:
    context_str = simple_formatter.context_formatter(results, max_chars=12000, include_ids=True)
    user_content = (
        f"<context>\n{context_str}\n</context>\n\n"
        f"<question>\n{query.strip()}\n</question>"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]