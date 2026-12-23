"""Sentence-aware overlapping text chunker for document ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """Represents a single indexed segment extracted from a document."""

    index: int
    content: str
    char_start: int
    char_end: int


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def normalize_whitespace(text: str) -> str:
    """Collapse erratic whitespace while keeping paragraph breaks readable."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_into_chunks(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """Split text into overlapping, sentence-aligned chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    normalized = normalize_whitespace(text)
    if not normalized:
        return []

    units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(normalized) if u.strip()]
    if not units:
        return []

    chunks: list[TextChunk] = []
    current_parts: list[str] = []
    current_len = 0
    cursor = 0
    chunk_start = 0

    for unit in units:
        # Handle unusually long single sentences by slicing safely on word bounds.
        if len(unit) > chunk_size:
            if current_parts:
                body = " ".join(current_parts).strip()
                chunks.append(
                    TextChunk(
                        index=len(chunks),
                        content=body,
                        char_start=chunk_start,
                        char_end=chunk_start + len(body),
                    )
                )
                current_parts = []
                current_len = 0

            words = unit.split()
            slice_parts: list[str] = []
            slice_len = 0
            for word in words:
                addition = len(word) + (1 if slice_parts else 0)
                if slice_parts and slice_len + addition > chunk_size:
                    body = " ".join(slice_parts)
                    chunks.append(
                        TextChunk(
                            index=len(chunks),
                            content=body,
                            char_start=cursor,
                            char_end=cursor + len(body),
                        )
                    )
                    overlap_tail = body[-chunk_overlap:].lstrip() if chunk_overlap else ""
                    slice_parts = [overlap_tail, word] if overlap_tail else [word]
                    slice_len = sum(len(p) for p in slice_parts) + (len(slice_parts) - 1)
                    cursor += max(1, len(body) - len(overlap_tail))
                else:
                    slice_parts.append(word)
                    slice_len += addition
            if slice_parts:
                body = " ".join(slice_parts)
                chunks.append(
                    TextChunk(
                        index=len(chunks),
                        content=body,
                        char_start=cursor,
                        char_end=cursor + len(body),
                    )
                )
                cursor += len(body) + 1
            chunk_start = cursor
            continue

        addition = len(unit) + (1 if current_parts else 0)
        if current_parts and current_len + addition > chunk_size:
            body = " ".join(current_parts).strip()
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    content=body,
                    char_start=chunk_start,
                    char_end=chunk_start + len(body),
                )
            )
            # Carry trailing sentences up to chunk_overlap characters.
            carry: list[str] = []
            carry_len = 0
            for part in reversed(current_parts):
                extra = len(part) + (1 if carry else 0)
                if carry and carry_len + extra > chunk_overlap:
                    break
                if not carry and len(part) > chunk_overlap:
                    carry.insert(0, part[-chunk_overlap:].lstrip())
                    break
                carry.insert(0, part)
                carry_len += extra

            chunk_start = max(0, chunk_start + len(body) - sum(len(p) for p in carry))
            current_parts = carry + [unit]
            current_len = sum(len(p) for p in current_parts) + len(current_parts) - 1
        else:
            current_parts.append(unit)
            current_len += addition

    if current_parts:
        body = " ".join(current_parts).strip()
        chunks.append(
            TextChunk(
                index=len(chunks),
                content=body,
                char_start=chunk_start,
                char_end=chunk_start + len(body),
            )
        )

    return chunks
