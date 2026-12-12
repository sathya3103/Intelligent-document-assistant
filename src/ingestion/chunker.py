"""Configurable text chunking strategies preserving document and page metadata."""

from __future__ import annotations

from typing import Literal

from src.ingestion.metadata_extractor import is_heading_line, normalize_heading
from src.ingestion.models import LoadedDocument, TextChunk

ChunkingStrategy = Literal["fixed", "recursive", "structure_aware"]


class DocumentChunker:
    """Splits LoadedDocument pages into metadata-rich TextChunk instances."""

    def __init__(
        self,
        strategy: ChunkingStrategy = "recursive",
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.strategy: ChunkingStrategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk_document(self, document: LoadedDocument) -> list[TextChunk]:
        """Chunk an entire LoadedDocument while maintaining sequential chunk indices."""
        chunks: list[TextChunk] = []
        chunk_index = 0

        for page in document.pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            if self.strategy == "fixed":
                segments = [(page.section_heading, seg) for seg in self._split_fixed(page_text)]
            elif self.strategy == "recursive":
                segments = [(page.section_heading, seg) for seg in self._split_recursive(page_text)]
            elif self.strategy == "structure_aware":
                segments = self._split_structure_aware(page_text, initial_heading=page.section_heading)
            else:
                raise ValueError(f"Unsupported chunking strategy: {self.strategy}")

            for heading, text_segment in segments:
                cleaned = text_segment.strip()
                if not cleaned:
                    continue
                chunk_id = f"{document.doc_id}_c{chunk_index:04d}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        doc_name=document.doc_name,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        section_heading=heading or page.section_heading,
                        source_location=f"{document.doc_name}#page={page.page_number}&chunk={chunk_index}",
                        text=cleaned,
                    )
                )
                chunk_index += 1

        return chunks

    def _split_fixed(self, text: str) -> list[str]:
        """Split text into fixed-size character windows with overlap."""
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.chunk_overlap
        results: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            segment = text[start:end].strip()
            if segment:
                results.append(segment)
            if end >= len(text):
                break
            start += step
        return results

    def _split_recursive(self, text: str) -> list[str]:
        """Recursively split text on preferred separators and merge with overlap."""
        pieces = self._recursive_pieces(text, self.separators)
        return self._merge_with_overlap(pieces)

    def _recursive_pieces(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._split_fixed(text)

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._split_fixed(text)

        if sep not in text:
            return self._recursive_pieces(text, remaining_seps)

        raw_splits = text.split(sep)
        pieces: list[str] = []
        for idx, part in enumerate(raw_splits):
            candidate = part if idx == len(raw_splits) - 1 or sep == "\n\n" else f"{part}{sep}"
            candidate = candidate.strip()
            if not candidate:
                continue
            if len(candidate) <= self.chunk_size:
                pieces.append(candidate)
            else:
                pieces.extend(self._recursive_pieces(candidate, remaining_seps))
        return pieces

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """Pack smaller pieces up to chunk_size while retaining tail overlap."""
        chunks: list[str] = []
        current = ""

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= self.chunk_size:
                current = f"{current}\n{piece}" if "\n" in piece else f"{current} {piece}"
            else:
                chunks.append(current)
                overlap_tail = current[-self.chunk_overlap :].strip() if self.chunk_overlap > 0 else ""
                if overlap_tail and len(overlap_tail) + 1 + len(piece) <= self.chunk_size:
                    current = f"{overlap_tail} {piece}".strip()
                else:
                    current = piece

        if current:
            chunks.append(current)
        return chunks

    def _split_structure_aware(
        self,
        text: str,
        initial_heading: str | None = None,
    ) -> list[tuple[str | None, str]]:
        """Group paragraphs under detected headings before recursively chunking sections."""
        sections: list[tuple[str | None, list[str]]] = []
        current_heading = initial_heading
        current_blocks: list[str] = []

        for block in text.split("\n\n"):
            stripped = block.strip()
            if not stripped:
                continue
            lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            if lines and is_heading_line(lines[0]):
                if current_blocks:
                    sections.append((current_heading, current_blocks))
                    current_blocks = []
                current_heading = normalize_heading(lines[0])
                current_blocks.append(stripped)
            else:
                current_blocks.append(stripped)

        if current_blocks:
            sections.append((current_heading, current_blocks))

        results: list[tuple[str | None, str]] = []
        for heading, blocks in sections:
            section_text = "\n\n".join(blocks)
            for sub_chunk in self._split_recursive(section_text):
                results.append((heading, sub_chunk))
        return results
