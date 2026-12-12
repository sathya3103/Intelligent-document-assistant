"""Metadata extraction and section heading detection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.{2,100})$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+)?\d+(?:\.\d+){0,3}[\.:]?\s+[A-Z][A-Za-z0-9 ,\-/()]{2,90}$",
    re.IGNORECASE,
)
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 \-/&:]{3,70}$")


def is_heading_line(line: str) -> bool:
    """Return True if a standalone line looks like a section or chapter heading."""
    candidate = line.strip()
    if not candidate or len(candidate) > 100:
        return False
    if candidate.endswith((".", "!", "?", ";", ",")):
        return False
    if _MARKDOWN_HEADING_RE.match(candidate):
        return True
    if _NUMBERED_HEADING_RE.match(candidate) and len(candidate.split()) <= 12:
        return True
    if _ALL_CAPS_HEADING_RE.match(candidate) and len(candidate.split()) <= 10:
        return True
    return False


def normalize_heading(line: str) -> str:
    """Clean markdown hashes and extra whitespace from a detected heading."""
    cleaned = re.sub(r"^#{1,6}\s+", "", line.strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_heading_in_text(text: str, fallback: str | None = None) -> str | None:
    """Return the first heading found in a text block, or fallback."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if is_heading_line(line):
            return normalize_heading(line)
    return fallback


def extract_document_metadata(
    doc_id: str,
    doc_name: str,
    file_path: Path,
    file_type: str,
    file_hash: str,
    size_bytes: int,
    page_count: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build normalized document-level metadata dictionary."""
    metadata: dict[str, Any] = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_type": file_type,
        "file_hash": file_hash,
        "size_bytes": size_bytes,
        "page_count": page_count,
        "source_location": str(file_path),
    }
    if extra:
        for key, value in extra.items():
            if value not in (None, ""):
                metadata[key] = value
    return metadata
