"""Stage 2 - Convert cleaned records into searchable text chunks.

Each record becomes one chunk:

    Category: Parking
    Question: Where can I park overnight?
    Answer: ...

A few answers are long (up to ~2,900 characters). Those are split into
overlapping windows of sentences, and every window repeats the category and
question header, so each chunk is understandable and retrievable on its own.
Every chunk keeps the `record_id` of the record it came from.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import pandas as pd

from rag import config
from rag.data_loader import DatasetSchema


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    record_id: int
    part: int            # 1-based part number within its record
    parts: int           # number of chunks made from the record
    title: str
    category: str
    source: str
    text: str            # the text that is embedded and shown to the LLM

    def to_dict(self) -> dict:
        return asdict(self)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def split_into_windows(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Pack sentences into windows of at most `max_words` words.

    Consecutive windows share up to `overlap_words` words of trailing
    sentences, so a fact that spans a boundary is still found. A single
    sentence longer than `max_words` is cut by words.
    """
    if len(text.split()) <= max_words:
        return [text]

    sentences: list[str] = []
    for sentence in _split_sentences(text):
        words = sentence.split()
        if len(words) <= max_words:
            sentences.append(sentence)
        else:
            step = max_words - overlap_words
            sentences.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), step))

    windows: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            windows.append(" ".join(current))
            # Carry trailing sentences into the next window as overlap.
            carry: list[str] = []
            for previous in reversed(current):
                if len(" ".join([previous] + carry).split()) > overlap_words:
                    break
                carry.insert(0, previous)
            current = carry
        current.append(sentence)
    if current:
        windows.append(" ".join(current))
    return windows


def build_chunks(
    records: pd.DataFrame,
    schema: DatasetSchema,
    max_words: int = config.CHUNK_MAX_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for row in records.itertuples(index=False):
        header_lines = []
        if row.category and row.category != "Uncategorized":
            header_lines.append(f"Category: {row.category}")
        if row.title:
            header_lines.append(f"{schema.title_label}: {row.title}")
        header = "\n".join(header_lines)

        windows = split_into_windows(row.content, max_words, overlap_words)
        for part, window in enumerate(windows, start=1):
            # Without a content label (several "column: value" lines) the text is used as is.
            label = schema.content_label
            if len(windows) > 1:
                label = f"{label} (part {part} of {len(windows)})".strip()
            body = f"{label}: {window}" if label else window
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    record_id=int(row.record_id),
                    part=part,
                    parts=len(windows),
                    title=row.title,
                    category=row.category,
                    source=row.source,
                    text=f"{header}\n{body}" if header else body,
                )
            )
    return chunks
