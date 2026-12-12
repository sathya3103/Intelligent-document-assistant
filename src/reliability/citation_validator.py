"""Citation validation against retrieved document chunks and pagination metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.retrieval.models import RetrievedChunk

_CITATION_PATTERN = re.compile(r"\[([^,\[\]]+?),\s*p\.?\s*(\d+)\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?!\[[^,\[\]]+?,\s*p(?:__DOT__|\.)?\s*\d+\])(?=[A-Z0-9\[(])"
)

_ABBREVIATION_DOT_RE = re.compile(
    r"\b(e\.g|i\.e|vs|dr|mr|mrs|ms|prof|rs|no|fig|sec|dept|approx|est|pp?)\.",
    re.IGNORECASE,
)

_NON_FACTUAL_PREFIXES = (
    "i cannot answer",
    "based on the available documents, there is insufficient evidence",
    "insufficient evidence",
    "here is",
    "here are",
    "let me know",
    "please upload",
    "note:",
    "warning:",
)

_ATTRIBUTION_CARRIER_WORDS = frozenset(
    {
        "this",
        "that",
        "these",
        "those",
        "it",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "can",
        "could",
        "may",
        "might",
        "be",
        "been",
        "being",
        "has",
        "have",
        "information",
        "info",
        "detail",
        "details",
        "fact",
        "facts",
        "answer",
        "result",
        "above",
        "below",
        "following",
        "preceding",
        "same",
        "all",
        "both",
        "source",
        "sources",
        "reference",
        "references",
        "ref",
        "citation",
        "citations",
        "document",
        "documents",
        "doc",
        "docs",
        "file",
        "files",
        "passage",
        "passages",
        "context",
        "text",
        "section",
        "page",
        "pages",
        "excerpt",
        "found",
        "located",
        "stated",
        "mentioned",
        "noted",
        "explained",
        "described",
        "specified",
        "reported",
        "listed",
        "shown",
        "provided",
        "available",
        "covered",
        "discussed",
        "confirmed",
        "verified",
        "supported",
        "backed",
        "see",
        "refer",
        "check",
        "read",
        "according",
        "to",
        "in",
        "on",
        "at",
        "from",
        "by",
        "for",
        "of",
        "with",
        "into",
        "as",
        "here",
        "there",
        "more",
        "further",
        "full",
        "directly",
        "explicitly",
        "clearly",
        "and",
        "or",
        "also",
    }
)


@dataclass(slots=True)
class ParsedCitation:
    """Single citation occurrence extracted from generated answer text."""

    raw_text: str
    doc_name: str
    page_number: int
    matched_chunk_id: str | None
    matched_doc_id: str | None
    is_valid: bool
    validation_error: str | None = None
    page_numbering_mode: str | None = None
    page_numbering_note: str | None = None


@dataclass(slots=True)
class MissingCitationClaim:
    """Factual sentence in the answer that lacks an inline [Doc, p. X] citation."""

    sentence_index: int
    sentence_text: str
    reason: str = "Factual statement has no inline [Document Name, p. X] citation."


@dataclass(slots=True)
class CitationValidationResult:
    """Structured citation validation output preserving valid, invalid, and missing citations."""

    valid_citations: list[ParsedCitation] = field(default_factory=list)
    invalid_citations: list[ParsedCitation] = field(default_factory=list)
    missing_citations: list[MissingCitationClaim] = field(default_factory=list)
    citation_coverage: float = 0.0
    total_citations: int = 0
    total_factual_sentences: int = 0
    cited_factual_sentences: int = 0
    unique_cited_chunk_ids: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    is_valid: bool = True


def split_sentences_preserving_citations(text: str) -> list[str]:
    """Split text into sentences without breaking inside [Doc, p. X] tags or abbreviations."""
    if not text or not text.strip():
        return []

    # Protect "p. 4" inside brackets and common abbreviations (e.g., Rs., Dr., No.)
    protected = re.sub(r"(\[[^\[\]]*?p)\.\s*(\d+\])", r"\1__DOT__\2", text.strip())
    protected = _ABBREVIATION_DOT_RE.sub(lambda m: f"{m.group(1)}__DOT__", protected)
    protected = re.sub(
        r"([.!?]\s*\[[^,\[\]]+?,\s*p__DOT__\s*\d+\])\s+(?=[A-Z0-9\[(])",
        r"\1\n",
        protected,
    )
    raw_lines = [line.strip() for line in protected.splitlines() if line.strip()]

    sentences: list[str] = []
    for line in raw_lines:
        # Strip markdown list prefixes cleanly
        cleaned_line = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line).strip()
        if not cleaned_line:
            continue
        parts = _SENTENCE_SPLIT_RE.split(cleaned_line)
        for part in parts:
            restored = part.replace("__DOT__", ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def is_attribution_only_sentence(sentence: str) -> bool:
    """Return True for meta-citation wrappers like 'This information can be found in [Doc, p. 1].'."""
    cleaned = sentence.strip()
    if not cleaned or not _CITATION_PATTERN.search(cleaned):
        return False
    lowered = cleaned.lower()
    if any(lowered.startswith(prefix) for prefix in _NON_FACTUAL_PREFIXES):
        return False

    remainder = _CITATION_PATTERN.sub(" ", cleaned)
    if re.search(r"\d", remainder):
        return False
    words = re.findall(r"[a-z]+", remainder.lower())
    return all(word in _ATTRIBUTION_CARRIER_WORDS for word in words)


def is_factual_sentence(sentence: str) -> bool:
    """Heuristic filter distinguishing factual statements from conversational/refusal/meta lines."""
    cleaned = sentence.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if any(lowered.startswith(prefix) for prefix in _NON_FACTUAL_PREFIXES):
        return False
    if cleaned.endswith("?") or cleaned.startswith("#"):
        return False
    if is_attribution_only_sentence(cleaned):
        return False
    without_cites = _CITATION_PATTERN.sub("", cleaned).strip()
    words = re.findall(r"[A-Za-z0-9]+", without_cites)
    if len(words) >= 4:
        return True
    # Concise numerical/date claims like "Budget: Rs. 250000" or "Deadline: December 2027"
    return len(words) >= 2 and bool(re.search(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", without_cites))


def normalize_sentences_with_attributions(text: str) -> list[str]:
    """Split sentences and attach trailing pure citation/attribution carriers onto preceding uncited claims."""
    raw_sentences = split_sentences_preserving_citations(text)
    if not raw_sentences:
        return []

    normalized: list[str] = []
    pending_uncited_indices: list[int] = []
    leading_cites: list[str] = []

    for sent in raw_sentences:
        if is_attribution_only_sentence(sent):
            cite_tags = [m.group(0) for m in _CITATION_PATTERN.finditer(sent)]
            if cite_tags:
                joined_cites = " ".join(cite_tags)
                if pending_uncited_indices:
                    for idx in pending_uncited_indices:
                        normalized[idx] = f"{normalized[idx].rstrip()} {joined_cites}"
                    pending_uncited_indices.clear()
                elif normalized and is_factual_sentence(normalized[-1]) and not _CITATION_PATTERN.search(normalized[-1]):
                    normalized[-1] = f"{normalized[-1].rstrip()} {joined_cites}"
                else:
                    leading_cites.extend(cite_tags)
            continue

        current = sent
        if leading_cites and is_factual_sentence(current) and not _CITATION_PATTERN.search(current):
            current = f"{current.rstrip()} {' '.join(leading_cites)}"
            leading_cites.clear()
        elif leading_cites:
            leading_cites.clear()

        normalized.append(current)
        if is_factual_sentence(current):
            if _CITATION_PATTERN.search(current):
                pending_uncited_indices.clear()
            else:
                pending_uncited_indices.append(len(normalized) - 1)
        else:
            pending_uncited_indices.clear()

    return normalized


class CitationValidator:
    """Validates inline [Document Name, p. X] citations against retrieved chunks."""

    def validate(
        self,
        answer_text: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        doc_metadata_map: dict[str, dict[str, Any]] | None = None,
    ) -> CitationValidationResult:
        """Extract all citations, verify doc & page match, and measure factual citation coverage."""
        if not answer_text or not answer_text.strip():
            return CitationValidationResult(
                citation_coverage=0.0,
                is_valid=False,
                validation_errors=["Answer text is empty."],
            )

        meta_map = doc_metadata_map or {}
        docs_by_lower: dict[str, list[RetrievedChunk]] = {}
        for chunk in retrieved_chunks:
            docs_by_lower.setdefault(chunk.doc_name.strip().lower(), []).append(chunk)

        valid_citations: list[ParsedCitation] = []
        invalid_citations: list[ParsedCitation] = []
        validation_errors: list[str] = []
        unique_chunk_ids: list[str] = []
        seen_chunk_ids: set[str] = set()

        for match in _CITATION_PATTERN.finditer(answer_text):
            raw_text = match.group(0)
            ref_doc = match.group(1).strip()
            ref_page = int(match.group(2))
            doc_chunks = docs_by_lower.get(ref_doc.lower())

            if not doc_chunks:
                err = (
                    f"Fabricated or unretrieved document reference {raw_text}: "
                    f"'{ref_doc}' is not present in retrieved context."
                )
                invalid_citations.append(
                    ParsedCitation(
                        raw_text=raw_text,
                        doc_name=ref_doc,
                        page_number=ref_page,
                        matched_chunk_id=None,
                        matched_doc_id=None,
                        is_valid=False,
                        validation_error=err,
                    )
                )
                validation_errors.append(err)
                continue

            matched = next((c for c in doc_chunks if c.page_number == ref_page), None)
            if matched is None:
                available_pages = sorted({c.page_number for c in doc_chunks})
                err = (
                    f"Invalid page reference {raw_text}: retrieved chunks for '{ref_doc}' "
                    f"only cover page(s) {available_pages}."
                )
                invalid_citations.append(
                    ParsedCitation(
                        raw_text=raw_text,
                        doc_name=ref_doc,
                        page_number=ref_page,
                        matched_chunk_id=None,
                        matched_doc_id=doc_chunks[0].doc_id,
                        is_valid=False,
                        validation_error=err,
                    )
                )
                validation_errors.append(err)
                continue

            chunk_meta = meta_map.get(matched.doc_id) or matched.metadata or {}
            page_mode = chunk_meta.get("page_numbering_mode")
            page_note = chunk_meta.get("page_numbering_note")

            valid_citations.append(
                ParsedCitation(
                    raw_text=raw_text,
                    doc_name=matched.doc_name,
                    page_number=matched.page_number,
                    matched_chunk_id=matched.chunk_id,
                    matched_doc_id=matched.doc_id,
                    is_valid=True,
                    page_numbering_mode=str(page_mode) if page_mode else None,
                    page_numbering_note=str(page_note) if page_note else None,
                )
            )
            if matched.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(matched.chunk_id)
                unique_chunk_ids.append(matched.chunk_id)

        sentences = normalize_sentences_with_attributions(answer_text)
        valid_pairs = {
            (c.doc_name.strip().lower(), c.page_number) for c in valid_citations
        }
        missing_citations: list[MissingCitationClaim] = []
        factual_count = 0
        cited_factual_count = 0

        for idx, sentence in enumerate(sentences):
            if not is_factual_sentence(sentence):
                continue
            factual_count += 1
            sent_pairs = [
                (doc.strip().lower(), int(page))
                for doc, page in _CITATION_PATTERN.findall(sentence)
            ]
            if not sent_pairs:
                missing_citations.append(
                    MissingCitationClaim(
                        sentence_index=idx,
                        sentence_text=sentence,
                    )
                )
            elif any(pair in valid_pairs for pair in sent_pairs):
                cited_factual_count += 1

        if factual_count > 0:
            coverage = round(cited_factual_count / float(factual_count), 3)
        else:
            coverage = 1.0 if not invalid_citations else 0.0

        return CitationValidationResult(
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            missing_citations=missing_citations,
            citation_coverage=coverage,
            total_citations=len(valid_citations) + len(invalid_citations),
            total_factual_sentences=factual_count,
            cited_factual_sentences=cited_factual_count,
            unique_cited_chunk_ids=unique_chunk_ids,
            validation_errors=validation_errors,
            is_valid=(len(invalid_citations) == 0 and len(validation_errors) == 0),
        )
