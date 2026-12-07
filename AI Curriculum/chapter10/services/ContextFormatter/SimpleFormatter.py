from services.ContextFormatter.context_formatter import ContextFormatter
from models.SearchResponse import SearchResult

class SimpleFormatter(ContextFormatter):
    def context_formatter(
        self,
        results: list[SearchResult],
        max_chars: int = 12_000,
        include_ids: bool = False,
    ) -> str:
        if not results:
            return "No relevant context available."

        blocks: list[str] = []
        used_chars = 0

        for idx, item in enumerate(results, start=1):
            meta = [f"Title: {item.title.strip()}", f"Category: {item.category.strip()}"]
            if include_ids:
                meta.append(f"Doc ID: {item.document_id}")
                meta.append(f"Chunk ID: {item.chunk_id}")
                meta.append(f"Score: {item.score}")

            header = f"[{idx}] " + " | ".join(meta)
            body = item.text.strip()
            block = f"{header}\n{body}"

            separator_len = 2 if blocks else 0
            if used_chars + separator_len + len(block) > max_chars:
                break

            blocks.append(block)
            used_chars += separator_len + len(block)

        return "\n\n".join(blocks) if blocks else "No relevant context available."

simple_formatter = SimpleFormatter()