"""Tests for multi-format document loading, cleaning, validation, and metadata extraction."""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
import pytest

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.models import DocumentExtractionError, DocumentValidationError
from src.ingestion.text_cleaner import clean_text, remove_repeated_headers_footers


def _create_sample_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _create_sample_docx(path: Path) -> Path:
    doc = docx.Document()
    doc.core_properties.title = "System Architecture Spec"
    doc.core_properties.author = "Engineering Team"
    doc.add_heading("1. Overview", level=1)
    doc.add_paragraph("Retrieval-Augmented Generation grounds LLM answers in verified sources.")
    doc.add_page_break()
    doc.add_heading("2. Evaluation Metrics", level=1)
    doc.add_paragraph("Precision@K and Mean Reciprocal Rank measure retrieval quality.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Purpose"
    table.cell(1, 0).text = "Faithfulness"
    table.cell(1, 1).text = "Grounding check"
    doc.save(str(path))
    return path


def test_clean_text_removes_artifacts_and_repairs_hyphens() -> None:
    raw = "Intro\x00duction\r\n\r\nThis docu-\nment tests\u00a0clean\u200bing.\n\n\n\nEnd."
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "\u00a0" not in cleaned
    assert "\u200b" not in cleaned
    assert "document" in cleaned
    assert "\n\n\n" not in cleaned


def test_remove_repeated_headers_footers() -> None:
    pages = [
        "ACME Confidential\nPage body one.\nPage Footer",
        "ACME Confidential\nPage body two.\nPage Footer",
        "ACME Confidential\nPage body three.\nPage Footer",
    ]
    cleaned = remove_repeated_headers_footers(pages)
    assert cleaned == ["Page body one.", "Page body two.", "Page body three."]


def test_pdf_loading_preserves_pages_and_headings(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(
        tmp_path / "sample.pdf",
        [
            "ACME Header\n1. Introduction\nFirst page discusses vector databases.",
            "ACME Header\nSecond page explains hybrid retrieval.",
            "ACME Header\n2. Conclusion\nThird page summarizes findings.",
        ],
    )
    loader = DocumentLoader()
    loaded = loader.load(pdf_path)

    assert loaded.file_type == "pdf"
    assert loaded.page_count == 3
    assert len(loaded.pages) == 3
    assert loaded.pages[0].page_number == 1
    assert loaded.pages[0].section_heading == "1. Introduction"
    assert "ACME Header" not in loaded.pages[0].text
    assert loaded.pages[2].section_heading == "2. Conclusion"
    assert loaded.pages[1].source_location == "sample.pdf#page=2"


def test_docx_loading_extracts_headings_pages_and_tables(tmp_path: Path) -> None:
    docx_path = _create_sample_docx(tmp_path / "spec.docx")
    loader = DocumentLoader()
    loaded = loader.load(docx_path)

    assert loaded.file_type == "docx"
    assert loaded.page_count == 2
    assert loaded.metadata.get("title") == "System Architecture Spec"
    assert loaded.pages[0].section_heading == "1. Overview"
    assert loaded.pages[1].section_heading == "2. Evaluation Metrics"
    assert "Faithfulness | Grounding check" in loaded.pages[1].text


def test_txt_loading_honors_form_feeds_and_sanitizes_name(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("# Chapter One\nAlpha text.\f# Chapter Two\nBeta text.", encoding="utf-8")

    loader = DocumentLoader()
    loaded = loader.load(txt_path, doc_name="../../weird$file.txt")

    assert loaded.doc_name == "weird_file.txt"
    assert loaded.page_count == 2
    assert loaded.pages[0].section_heading == "Chapter One"
    assert loaded.pages[1].page_number == 2
    assert loaded.pages[1].section_heading == "Chapter Two"


def test_validation_rejects_empty_missing_and_unsupported_files(tmp_path: Path) -> None:
    loader = DocumentLoader()

    with pytest.raises(DocumentValidationError, match="File not found"):
        loader.load(tmp_path / "missing.txt")

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_bytes(b"")
    with pytest.raises(DocumentValidationError, match="empty"):
        loader.load(empty_txt)

    bad_ext = tmp_path / "script.py"
    bad_ext.write_text("print('hi')", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="Unsupported file format"):
        loader.load(bad_ext)


def test_corrupted_pdf_docx_and_binary_txt_raise_extraction_error(tmp_path: Path) -> None:
    loader = DocumentLoader()

    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"not a real pdf content")
    with pytest.raises(DocumentExtractionError):
        loader.load(bad_pdf)

    bad_docx = tmp_path / "broken.docx"
    bad_docx.write_bytes(b"not a zip archive")
    with pytest.raises(DocumentExtractionError, match="Corrupted DOCX"):
        loader.load(bad_docx)

    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"\x00\x01\x02binary payload")
    with pytest.raises(DocumentExtractionError, match="binary data"):
        loader.load(binary_txt)


def test_whitespace_only_txt_raises_extraction_error(tmp_path: Path) -> None:
    blank = tmp_path / "blank.txt"
    blank.write_text("   \n\n\t  ", encoding="utf-8")
    loader = DocumentLoader()
    with pytest.raises(DocumentExtractionError, match="No extractable text"):
        loader.load(blank)
