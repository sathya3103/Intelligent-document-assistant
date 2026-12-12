"""Data models and exceptions for the document ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class IngestionError(Exception):
    """Base exception for ingestion failures."""


class DocumentValidationError(IngestionError):
    """Raised when an uploaded file fails extension, size, or integrity validation."""


class DocumentExtractionError(IngestionError):
    """Raised when text cannot be extracted or the document contains no usable text."""


class DuplicateDocumentError(IngestionError):
    """Raised when a document with an identical SHA-256 hash is already indexed."""

    def __init__(self, message: str, existing_doc_id: str | None = None) -> None:
        super().__init__(message)
        self.existing_doc_id = existing_doc_id


@dataclass(slots=True)
class PageContent:
    """Extracted text and location metadata for a single logical page or section."""

    page_number: int
    text: str
    section_heading: str | None = None
    source_location: str = ""


@dataclass(slots=True)
class LoadedDocument:
    """Validated and extracted document ready for chunking and indexing."""

    doc_id: str
    doc_name: str
    file_path: Path
    file_type: str
    file_hash: str
    size_bytes: int
    page_count: int
    pages: list[PageContent]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


@dataclass(slots=True)
class TextChunk:
    """A single chunk with complete traceability metadata."""

    chunk_id: str
    doc_id: str
    doc_name: str
    chunk_index: int
    page_number: int
    section_heading: str | None
    source_location: str
    text: str
    char_count: int = 0
    token_estimate: int = 0

    def __post_init__(self) -> None:
        if self.char_count == 0:
            self.char_count = len(self.text)
        if self.token_estimate == 0:
            self.token_estimate = max(1, len(self.text.split()))

    def to_chroma_metadata(self) -> dict[str, str | int]:
        """Serialize chunk metadata into Chroma-compatible primitive types."""
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page_number": int(self.page_number),
            "chunk_id": self.chunk_id,
            "chunk_index": int(self.chunk_index),
            "section_heading": self.section_heading or "",
            "source_location": self.source_location,
            "char_count": int(self.char_count),
            "token_estimate": int(self.token_estimate),
        }
