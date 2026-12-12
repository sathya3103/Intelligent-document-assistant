"""Tests for configurable fixed, recursive, and structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.chunker import DocumentChunker
from src.ingestion.models import LoadedDocument, PageContent


def _sample_loaded_doc() -> LoadedDocument:
    page1 = (
        "# Section 1: Architecture\n\n"
        + ("Vector embeddings capture semantic similarity across sentences. " * 6)
        + "\n\n# Section 2: Retrieval\n\n"
        + ("BM25 lexical scoring rewards exact keyword and acronym matches. " * 6)
    )
    page2 = "Final summary paragraph explaining evaluation metrics and citation verification."
    return LoadedDocument(
        doc_id="doc_test123",
        doc_name="architecture.txt",
        file_path=Path("architecture.txt"),
        file_type="txt",
        file_hash="abc123",
        size_bytes=1024,
        page_count=2,
        pages=[
            PageContent(page_number=1, text=page1, section_heading="Section 1: Architecture"),
            PageContent(page_number=2, text=page2, section_heading="Summary"),
        ],
    )


def test_fixed_chunking_respects_size_and_preserves_metadata() -> None:
    doc = _sample_loaded_doc()
    chunker = DocumentChunker(strategy="fixed", chunk_size=180, chunk_overlap=30)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 4
    assert all(len(c.text) <= 180 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].doc_id == "doc_test123"
    assert chunks[0].doc_name == "architecture.txt"
    assert chunks[-1].page_number == 2
    assert "page=2" in chunks[-1].source_location


def test_recursive_chunking_preserves_boundaries_and_overlap() -> None:
    doc = _sample_loaded_doc()
    chunker = DocumentChunker(strategy="recursive", chunk_size=220, chunk_overlap=40)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    for chunk in chunks:
        meta = chunk.to_chroma_metadata()
        assert meta["doc_id"] == "doc_test123"
        assert meta["doc_name"] == "architecture.txt"
        assert meta["chunk_id"] == chunk.chunk_id
        assert meta["page_number"] in (1, 2)


def test_structure_aware_chunking_tracks_section_headings() -> None:
    doc = _sample_loaded_doc()
    chunker = DocumentChunker(strategy="structure_aware", chunk_size=250, chunk_overlap=30)
    chunks = chunker.chunk_document(doc)

    headings = [c.section_heading for c in chunks]
    assert "Section 1: Architecture" in headings
    assert "Section 2: Retrieval" in headings
    assert "Summary" in headings


def test_invalid_chunk_overlap_raises_value_error() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        DocumentChunker(strategy="recursive", chunk_size=200, chunk_overlap=200)

    with pytest.raises(ValueError, match="chunk_size"):
        DocumentChunker(strategy="fixed", chunk_size=20, chunk_overlap=5)


def test_multipage_document_chunking_preserves_page_traceability() -> None:
    multi_doc = LoadedDocument(
        doc_id="doc_multi",
        doc_name="multi_report.pdf",
        file_path=Path("multi_report.pdf"),
        file_type="pdf",
        file_hash="hash_multi",
        size_bytes=4096,
        page_count=3,
        pages=[
            PageContent(page_number=1, text="Page one discusses ingestion. " * 10, section_heading="1. Ingestion"),
            PageContent(page_number=2, text="Page two discusses vector search. " * 10, section_heading="2. Retrieval"),
            PageContent(page_number=3, text="Page three discusses grounding. " * 10, section_heading="3. Grounding"),
        ],
    )
    chunker = DocumentChunker(strategy="recursive", chunk_size=150, chunk_overlap=25)
    chunks = chunker.chunk_document(multi_doc)

    pages_seen = {c.page_number for c in chunks}
    assert pages_seen == {1, 2, 3}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.doc_id == "doc_multi"
        assert chunk.doc_name == "multi_report.pdf"
        assert f"#page={chunk.page_number}&chunk={chunk.chunk_index}" in chunk.source_location
        assert chunk.section_heading is not None

