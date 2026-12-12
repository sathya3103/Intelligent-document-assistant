"""Multi-format document validation and text extraction (PDF, DOCX, TXT)."""

from __future__ import annotations

import uuid
import zipfile
from pathlib import Path
from typing import Iterable

import docx
import pymupdf
from pypdf import PdfReader

from src.ingestion.metadata_extractor import (
    detect_heading_in_text,
    extract_document_metadata,
    is_heading_line,
    normalize_heading,
)
from src.ingestion.models import (
    DocumentExtractionError,
    DocumentValidationError,
    LoadedDocument,
    PageContent,
)
from src.ingestion.text_cleaner import clean_text, remove_repeated_headers_footers
from src.utils.helpers import compute_sha256_file, sanitize_filename
from src.utils.logging_config import get_logger

logger = get_logger("ingestion.loader")


class DocumentLoader:
    """Validates and extracts page-aware text from PDF, DOCX, and TXT files."""

    def __init__(
        self,
        allowed_extensions: Iterable[str] = (".pdf", ".docx", ".txt"),
        max_file_size_mb: int = 50,
    ) -> None:
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

    def validate_file(self, file_path: Path) -> None:
        """Verify file exists, is non-empty, within size limit, and has an allowed extension."""
        if not file_path.exists() or not file_path.is_file():
            raise DocumentValidationError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in self.allowed_extensions:
            raise DocumentValidationError(
                f"Unsupported file format '{ext}' for '{file_path.name}'. "
                f"Allowed formats: {', '.join(self.allowed_extensions)}"
            )

        size_bytes = file_path.stat().st_size
        if size_bytes == 0:
            raise DocumentValidationError(f"File '{file_path.name}' is empty (0 bytes).")

        if size_bytes > self.max_file_size_bytes:
            limit_mb = self.max_file_size_bytes // (1024 * 1024)
            raise DocumentValidationError(
                f"File '{file_path.name}' exceeds maximum allowed size of {limit_mb} MB."
            )

    def load(self, file_path: Path, doc_name: str | None = None) -> LoadedDocument:
        """Validate and extract text and metadata from a supported document."""
        file_path = Path(file_path)
        self.validate_file(file_path)

        resolved_name = sanitize_filename(doc_name or file_path.name)
        ext = file_path.suffix.lower()
        size_bytes = file_path.stat().st_size
        file_hash = compute_sha256_file(file_path)
        doc_id = f"doc_{file_hash[:12]}_{uuid.uuid4().hex[:6]}"

        logger.info("Loading document '%s' (%s, %d bytes)", resolved_name, ext, size_bytes)

        if ext == ".pdf":
            pages, extra_meta = self._load_pdf(file_path, resolved_name)
        elif ext == ".docx":
            pages, extra_meta = self._load_docx(file_path, resolved_name)
        elif ext == ".txt":
            pages, extra_meta = self._load_txt(file_path, resolved_name)
        else:
            raise DocumentValidationError(f"Unsupported extension: {ext}")

        non_empty_pages = [p for p in pages if p.text.strip()]
        if not non_empty_pages:
            raise DocumentExtractionError(
                f"No extractable text found in '{resolved_name}'. "
                "The file may be blank, image-only (scanned), or contain no readable characters."
            )

        metadata = extract_document_metadata(
            doc_id=doc_id,
            doc_name=resolved_name,
            file_path=file_path,
            file_type=ext.lstrip("."),
            file_hash=file_hash,
            size_bytes=size_bytes,
            page_count=len(pages),
            extra=extra_meta,
        )

        return LoadedDocument(
            doc_id=doc_id,
            doc_name=resolved_name,
            file_path=file_path,
            file_type=ext.lstrip("."),
            file_hash=file_hash,
            size_bytes=size_bytes,
            page_count=len(pages),
            pages=non_empty_pages,
            metadata=metadata,
        )

    def _load_pdf(self, file_path: Path, doc_name: str) -> tuple[list[PageContent], dict[str, str]]:
        """Extract page-level text from PDF using PyMuPDF, with pypdf fallback."""
        raw_pages: list[str] = []
        extra_meta: dict[str, str] = {}

        try:
            with pymupdf.open(file_path) as pdf:
                if pdf.needs_pass:
                    raise DocumentExtractionError(
                        f"PDF '{doc_name}' is password-protected and cannot be read."
                    )
                pdf_meta = pdf.metadata or {}
                if pdf_meta.get("title"):
                    extra_meta["title"] = str(pdf_meta["title"])
                if pdf_meta.get("author"):
                    extra_meta["author"] = str(pdf_meta["author"])

                for page in pdf:
                    raw_pages.append(page.get_text("text") or "")
        except DocumentExtractionError:
            raise
        except Exception as pymupdf_err:
            logger.warning(
                "PyMuPDF failed for '%s' (%s); attempting pypdf fallback.",
                doc_name,
                pymupdf_err,
            )
            try:
                reader = PdfReader(str(file_path))
                if reader.is_encrypted:
                    raise DocumentExtractionError(
                        f"PDF '{doc_name}' is encrypted and cannot be read."
                    )
                for page in reader.pages:
                    raw_pages.append(page.extract_text() or "")
            except DocumentExtractionError:
                raise
            except Exception as pypdf_err:
                raise DocumentExtractionError(
                    f"Corrupted or unreadable PDF '{doc_name}': {pymupdf_err}"
                ) from pypdf_err

        cleaned_raw = [clean_text(text) for text in raw_pages]
        cleaned_raw = remove_repeated_headers_footers(cleaned_raw)

        pages: list[PageContent] = []
        last_heading: str | None = None
        for idx, text in enumerate(cleaned_raw, start=1):
            heading = detect_heading_in_text(text, fallback=last_heading)
            if heading:
                last_heading = heading
            pages.append(
                PageContent(
                    page_number=idx,
                    text=text,
                    section_heading=heading,
                    source_location=f"{doc_name}#page={idx}",
                )
            )
        return pages, extra_meta

    def _load_docx(self, file_path: Path, doc_name: str) -> tuple[list[PageContent], dict[str, str]]:
        """Extract paragraphs, headings, and tables from DOCX with logical page-break tracking.

        Limitation: DOCX is a flow-based XML format without fixed rendered page boundaries.
        Page numbers reflect explicit ``w:br type="page"`` or cached ``w:lastRenderedPageBreak``
        markers when present (defaulting to ``1`` otherwise) and do not guarantee exact
        Word-rendered pagination.
        """
        if not zipfile.is_zipfile(file_path):
            raise DocumentExtractionError(
                f"Corrupted DOCX file '{doc_name}': invalid Office Open XML archive."
            )

        try:
            document = docx.Document(str(file_path))
        except Exception as err:
            raise DocumentExtractionError(f"Failed to parse DOCX '{doc_name}': {err}") from err

        extra_meta: dict[str, str] = {
            "page_numbering_mode": "logical_docx_breaks",
            "page_numbering_note": (
                "DOCX page numbers reflect explicit/cached XML page-break markers, "
                "not guaranteed rendered Word pages."
            ),
        }
        core = document.core_properties
        if getattr(core, "title", None):
            extra_meta["title"] = str(core.title)
        if getattr(core, "author", None):
            extra_meta["author"] = str(core.author)

        page_buckets: list[list[str]] = [[]]
        page_headings: list[str | None] = [None]
        page_has_heading: list[bool] = [False]
        current_heading: str | None = None

        for paragraph in document.paragraphs:
            xml = paragraph._element.xml
            has_page_break = 'w:type="page"' in xml or "lastRenderedPageBreak" in xml
            if has_page_break and page_buckets[-1]:
                page_buckets.append([])
                page_headings.append(current_heading)
                page_has_heading.append(False)

            text = clean_text(paragraph.text)
            if not text:
                continue

            style_name = (paragraph.style.name or "").lower() if paragraph.style else ""
            if style_name.startswith("heading") or is_heading_line(text):
                current_heading = normalize_heading(text)
                if not page_has_heading[-1]:
                    page_headings[-1] = current_heading
                    page_has_heading[-1] = True

            page_buckets[-1].append(text)

        for table in document.tables:
            table_rows: list[str] = []
            for row in table.rows:
                cells = [clean_text(cell.text) for cell in row.cells]
                non_empty_cells = [c for c in cells if c]
                if non_empty_cells:
                    table_rows.append(" | ".join(non_empty_cells))
            if table_rows:
                page_buckets[-1].append("\n".join(table_rows))

        pages: list[PageContent] = []
        for idx, lines in enumerate(page_buckets, start=1):
            joined = clean_text("\n\n".join(lines))
            pages.append(
                PageContent(
                    page_number=idx,
                    text=joined,
                    section_heading=page_headings[idx - 1],
                    source_location=f"{doc_name}#page={idx}",
                )
            )
        return pages, extra_meta

    def _load_txt(self, file_path: Path, doc_name: str) -> tuple[list[PageContent], dict[str, str]]:
        """Extract text from UTF-8/legacy-encoded TXT files, honoring form-feed page breaks."""
        raw_bytes = file_path.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            raise DocumentExtractionError(
                f"File '{doc_name}' appears to contain binary data and cannot be read as plain text."
            )

        decoded: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            raise DocumentExtractionError(f"Unable to decode text file '{doc_name}' with supported encodings.")

        raw_pages = decoded.split("\f") if "\f" in decoded else [decoded]
        pages: list[PageContent] = []
        last_heading: str | None = None
        for idx, raw_page in enumerate(raw_pages, start=1):
            cleaned = clean_text(raw_page)
            heading = detect_heading_in_text(cleaned, fallback=last_heading)
            if heading:
                last_heading = heading
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    section_heading=heading,
                    source_location=f"{doc_name}#page={idx}",
                )
            )
        return pages, {}
