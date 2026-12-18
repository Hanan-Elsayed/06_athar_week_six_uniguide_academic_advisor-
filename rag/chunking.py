"""
chunking.py
-----------
Splits the text produced by document_loader.py into small, meaningful
chunks, each carrying metadata (source document + section heading) so
that answers can later be grounded with a reference.

Strategy: split each section into paragraphs, then greedily pack
paragraphs into chunks up to `max_chars`, so a chunk is never bigger
than needed and rarely splits a sentence in half. A small overlap is
kept between consecutive chunks of the same section so that context
isn't lost at a chunk boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .document_loader import LoadedDocument


@dataclass
class Chunk:
    text: str
    source: str       # document name
    heading: str       # section heading the chunk came from
    chunk_id: str      # stable id, e.g. "doc.docx::Section::0"


def _split_into_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in text.split("\n") if p.strip()]
    return parts


def chunk_section_text(text: str, max_chars: int = 600, overlap_chars: int = 100) -> List[str]:
    """
    Greedily pack paragraphs into chunks no longer than max_chars.
    A paragraph longer than max_chars on its own is split by length.
    """
    paragraphs = _split_into_paragraphs(text)
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = para if not current else f"{current}\n{para}"
        if len(candidate) <= max_chars:
            current = candidate
            continue

        # Current chunk is full; flush it.
        if current:
            chunks.append(current)

        if len(para) <= max_chars:
            current = para
        else:
            # Paragraph itself is too long (e.g. a big table) - hard split.
            start = 0
            while start < len(para):
                end = start + max_chars
                chunks.append(para[start:end])
                start = end
            current = ""

    if current:
        chunks.append(current)

    # Add light overlap between consecutive chunks so retrieval keeps
    # a bit of surrounding context across a boundary.
    if overlap_chars > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap_chars:]
            overlapped.append(f"{tail}\n{chunks[i]}")
        chunks = overlapped

    return chunks


def chunk_document(document: LoadedDocument, max_chars: int = 600, overlap_chars: int = 100) -> List[Chunk]:
    chunks: List[Chunk] = []
    for section in document.sections:
        pieces = chunk_section_text(section.text, max_chars=max_chars, overlap_chars=overlap_chars)
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    text=piece,
                    source=document.source_name,
                    heading=section.heading,
                    chunk_id=f"{document.source_name}::{section.heading}::{i}",
                )
            )
    return chunks
