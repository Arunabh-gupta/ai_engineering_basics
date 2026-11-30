import re
from collections.abc import Sequence

from .base import ChunkingStrategy, validate_size_and_overlap


def _split_units(text: str, separator: str) -> list[str]:
    return [unit.strip() for unit in re.split(separator, text.strip()) if unit.strip()]


def _pack_units(units: Sequence[str], chunk_size: int, overlap: int) -> list[str]:
    """Pack complete units; overlap repeats whole units from preceding chunks."""
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for unit in units:
        if current and current_length + 1 + len(unit) > chunk_size:
            chunks.append(" ".join(current))
            carried: list[str] = []
            carried_length = 0
            for previous in reversed(current):
                added_length = len(previous) + (1 if carried else 0)
                if carried_length + added_length > overlap:
                    break
                carried.insert(0, previous)
                carried_length += added_length
            current = carried
            current_length = carried_length + (1 if carried else 0)

        if current:
            current_length += 1
        current.append(unit)
        current_length += len(unit)

    if current:
        chunks.append(" ".join(current))
    return chunks


class SentenceAwareChunkingStrategy(ChunkingStrategy):
    """Pack sentences up to a character limit, preserving sentence boundaries."""

    def __init__(self, chunk_size: int = 1200, overlap: int = 0):
        validate_size_and_overlap(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        sentences = _split_units(text, r"(?<=[.!?])\s+")
        return _pack_units(sentences, self.chunk_size, self.overlap)


class ParagraphChunkingStrategy(ChunkingStrategy):
    """Pack paragraphs up to a character limit, preserving paragraph boundaries."""

    def __init__(self, chunk_size: int = 1200, overlap: int = 0):
        validate_size_and_overlap(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        paragraphs = _split_units(text, r"\n\s*\n")
        return _pack_units(paragraphs, self.chunk_size, self.overlap)
