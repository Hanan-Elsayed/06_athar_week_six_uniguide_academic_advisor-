"""
document_loader.py
-------------------
Extracts readable text from an uploaded document (DOCX) and keeps track
of which section (heading) each piece of text belongs to, so that later
pipeline stages (chunking, retrieval) can attach a useful source
reference to every chunk.

No RAG framework is used here - this is a small, hand-written reader
built on top of python-docx.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


@dataclass
class DocSection:
    """A contiguous piece of a document that belongs to one heading."""

    heading: str
    text: str = ""


@dataclass
class LoadedDocument:
    source_name: str
    sections: List[DocSection] = field(default_factory=list)

    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())


def _iter_block_items(document: Document):
    """
    Yield each paragraph and table in the document in the order they
    appear in the body. python-docx does not expose this directly, so
    we walk the underlying XML body ourselves.
    """
    parent_elm = document.element.body
    for child in parent_elm.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, document)
        elif child.tag.endswith("}tbl"):
            yield Table(child, document)


def _table_to_text(table: Table) -> str:
    """Render a table as simple pipe-separated rows so the text stays
    readable and searchable (e.g. 'CS101 | Intro to Programming | 3 credits')."""
    rows_text = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        if any(cells):
            rows_text.append(" | ".join(cells))
    return "\n".join(rows_text)


def _heading_level(style_name: str) -> int:
    """'Heading 2' -> 2, 'Title' -> 0, a heading style with no number -> 1."""
    if style_name.lower() == "title":
        return 0
    digits = "".join(ch for ch in style_name if ch.isdigit())
    return int(digits) if digits else 1


def load_docx(file_path: str, source_name: str | None = None) -> LoadedDocument:
    """
    Read a .docx file and return a LoadedDocument made of DocSection
    objects, one per heading encountered. Text that appears before the
    first heading is placed under a section called "Introduction".
    Tables are flattened to text and attached to the current section.
    """
    document = Document(file_path)
    loaded = LoadedDocument(source_name=source_name or file_path)

    current_heading = "Introduction"
    current_text_parts: List[str] = []
    # Heading path by level, e.g. {1: "5. Sample Semester Plan", 2: "Semester 1"},
    # so a sub-heading keeps its parent: "5. Sample Semester Plan > Semester 1".
    heading_path: dict[int, str] = {}

    def flush():
        text = "\n".join(p for p in current_text_parts if p.strip())
        if text.strip():
            loaded.sections.append(DocSection(heading=current_heading, text=text))

    for block in _iter_block_items(document):
        if isinstance(block, Paragraph):
            style_name = (block.style.name or "") if block.style else ""
            text = block.text.strip()
            if not text:
                continue
            if style_name.lower().startswith("heading") or style_name.lower() == "title":
                # New section starts here.
                flush()
                level = _heading_level(style_name)
                heading_path = {lvl: h for lvl, h in heading_path.items() if lvl < level}
                heading_path[level] = text
                current_heading = " > ".join(heading_path[lvl] for lvl in sorted(heading_path))
                current_text_parts = []
            else:
                current_text_parts.append(text)
        elif isinstance(block, Table):
            table_text = _table_to_text(block)
            if table_text:
                current_text_parts.append(table_text)

    flush()
    return loaded


def load_document(file_path: str, source_name: str | None = None) -> LoadedDocument:
    """
    Dispatch on file extension. Only DOCX is required by the
    assignment; PDF/TXT support can be added here later as an
    extension without touching the rest of the pipeline.
    """
    lower = file_path.lower()
    if lower.endswith(".docx"):
        return load_docx(file_path, source_name=source_name)
    if lower.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        doc = LoadedDocument(source_name=source_name or file_path)
        doc.sections.append(DocSection(heading="Document", text=text))
        return doc
    raise ValueError(f"Unsupported file type for: {file_path}. Only .docx and .txt are supported.")
