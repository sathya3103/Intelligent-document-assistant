"""Cross-document and claim-level contradiction detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.reliability.citation_validator import split_sentences_preserving_citations
from src.reliability.relevance_checker import extract_meaningful_terms
from src.retrieval.models import RetrievedChunk

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9-])[$€£]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9-])")
_CODE_RE = re.compile(r"\b[A-Z]{2,}-\d+\b")

_MONTH_ALIASES: dict[str, str] = {
    "january": "january",
    "jan": "january",
    "february": "february",
    "feb": "february",
    "march": "march",
    "mar": "march",
    "april": "april",
    "apr": "april",
    "may": "may",
    "june": "june",
    "jun": "june",
    "july": "july",
    "jul": "july",
    "august": "august",
    "aug": "august",
    "september": "september",
    "sept": "september",
    "sep": "september",
    "october": "october",
    "oct": "october",
    "november": "november",
    "nov": "november",
    "december": "december",
    "dec": "december",
}
_MONTH_RE = re.compile(
    r"\b(" + "|".join(_MONTH_ALIASES.keys()) + r")\b",
    re.IGNORECASE,
)

_NEGATION_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "cannot",
        "cant",
        "can't",
        "wont",
        "won't",
        "prohibited",
        "forbidden",
        "disallowed",
        "disabled",
        "ineligible",
        "denied",
        "without",
        "excluded",
    }
)
_AFFIRMATIVE_WORDS = frozenset(
    {
        "allowed",
        "permitted",
        "enabled",
        "eligible",
        "required",
        "receives",
        "receive",
        "grants",
        "grant",
        "approved",
        "included",
        "mandatory",
    }
)


def extract_date_tokens(text: str) -> set[str]:
    """Extract canonical month names from text so date-month mismatches are caught strictly."""
    return {
        _MONTH_ALIASES[m.lower()]
        for m in _MONTH_RE.findall(text)
        if m.lower() in _MONTH_ALIASES
    }


def extract_quantities(text: str) -> set[str]:
    """Extract normalized numbers, currencies, percentages, and error/policy codes."""
    quantities: set[str] = set()
    for match in _NUMBER_RE.findall(text):
        cleaned = match.replace(",", "").lstrip("$€£").rstrip("%").strip()
        if cleaned.endswith(".0"):
            cleaned = cleaned[:-2]
        if cleaned:
            quantities.add(cleaned)
    for code in _CODE_RE.findall(text):
        quantities.add(code.upper())
    return quantities


def extract_topic_terms(text: str) -> set[str]:
    """Return meaningful non-numeric topic terms for overlap comparison."""
    return {
        term
        for term in extract_meaningful_terms(text)
        if not term.isdigit() and len(term) >= 3
    }


def detect_polarity(text: str) -> str | None:
    """Return 'negative', 'positive', or None based on explicit polarity cues."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & _NEGATION_WORDS:
        return "negative"
    if words & _AFFIRMATIVE_WORDS:
        return "positive"
    return None


@dataclass(slots=True)
class DocumentConflict:
    """Preserved record of a disagreement between two retrieved document passages."""

    conflict_type: str  # "numerical_disagreement" | "polarity_disagreement"
    doc_a_name: str
    page_a: int
    chunk_id_a: str
    passage_a: str
    doc_b_name: str
    page_b: int
    chunk_id_b: str
    passage_b: str
    shared_topics: list[str]
    description: str
    qualifier_note: str | None = None
    page_note_a: str | None = None
    page_note_b: str | None = None


@dataclass(slots=True)
class ContradictionReport:
    """Summary of contradictions detected across retrieved chunks."""

    has_contradictions: bool = False
    conflicts: list[DocumentConflict] = field(default_factory=list)
    incidental_conflicts: list[DocumentConflict] = field(default_factory=list)
    summary: str = "No contradictions detected across retrieved passages."


def _detect_qualifier_note(sent_a: str, sent_b: str) -> str | None:
    """Identify differing time-period, legacy-edition, or conditional qualifiers."""
    notes: list[str] = []
    years_a = set(re.findall(r"\b20\d{2}\b", sent_a))
    years_b = set(re.findall(r"\b20\d{2}\b", sent_b))
    if years_a and years_b and years_a != years_b:
        notes.append(f"Different years/editions referenced ({sorted(years_a)} vs {sorted(years_b)})")
    elif ("legacy" in sent_a.lower()) != ("legacy" in sent_b.lower()):
        notes.append("One passage explicitly refers to a legacy/archived schedule")

    cond_markers = ("field", "travel", "encrypted", "exception", "unless", "except", "non-exempt")
    cond_a = [m for m in cond_markers if m in sent_a.lower()]
    cond_b = [m for m in cond_markers if m in sent_b.lower()]
    if bool(cond_a) != bool(cond_b):
        active = cond_a or cond_b
        notes.append(f"Conditional exception qualifier present ({', '.join(active)})")
    return "; ".join(notes) if notes else None


class ContradictionDetector:
    """Detects numerical and polarity disagreements across retrieved document passages."""

    def detect_document_conflicts(
        self,
        chunks: Sequence[RetrievedChunk],
        doc_metadata_map: dict[str, dict[str, Any]] | None = None,
        query: str | None = None,
    ) -> ContradictionReport:
        """Compare passages across chunks to surface conflicting values or rules.

        When ``query`` is supplied, conflicts whose shared topics do not overlap with the
        question's meaningful terms are separated into ``incidental_conflicts`` so unrelated
        background numbers in multi-topic chunks do not trigger false alarms.
        """
        if len(chunks) < 2:
            return ContradictionReport()

        meta_map = doc_metadata_map or {}
        query_topics = extract_topic_terms(query) if query and query.strip() else None
        entries: list[tuple[RetrievedChunk, str, set[str], set[str], str | None]] = []
        for chunk in chunks:
            for sent in split_sentences_preserving_citations(chunk.text):
                topics = extract_topic_terms(sent)
                if len(topics) < 2:
                    continue
                entries.append(
                    (chunk, sent, topics, extract_quantities(sent), detect_polarity(sent))
                )

        conflicts: list[DocumentConflict] = []
        incidental_conflicts: list[DocumentConflict] = []
        seen_pairs: set[tuple[str, str, str]] = set()

        for i in range(len(entries)):
            chunk_a, sent_a, topics_a, qty_a, pol_a = entries[i]
            for j in range(i + 1, len(entries)):
                chunk_b, sent_b, topics_b, qty_b, pol_b = entries[j]
                if chunk_a.chunk_id == chunk_b.chunk_id:
                    continue
                if chunk_a.doc_id == chunk_b.doc_id and chunk_a.page_number == chunk_b.page_number:
                    continue
                if (
                    re.sub(r"\s+", " ", sent_a.lower().strip())
                    == re.sub(r"\s+", " ", sent_b.lower().strip())
                ):
                    continue

                shared = topics_a & topics_b
                if len(shared) < 2:
                    continue
                union_size = len(topics_a | topics_b)
                overlap_ratio = len(shared) / float(min(len(topics_a), len(topics_b)))
                jaccard = len(shared) / float(union_size) if union_size else 0.0

                conflict_type: str | None = None
                detail = ""
                months_a = extract_date_tokens(sent_a)
                months_b = extract_date_tokens(sent_b)

                if qty_a and qty_b and qty_a != qty_b and overlap_ratio >= 0.5 and jaccard >= 0.3:
                    conflict_type = "numerical_disagreement"
                    detail = (
                        f"Conflicting numerical values on shared topic ({', '.join(sorted(shared)[:4])}): "
                        f"{chunk_a.doc_name} p.{chunk_a.page_number} states {sorted(qty_a)}, "
                        f"whereas {chunk_b.doc_name} p.{chunk_b.page_number} states {sorted(qty_b)}."
                    )
                elif (
                    months_a
                    and months_b
                    and months_a != months_b
                    and overlap_ratio >= 0.5
                    and jaccard >= 0.3
                ):
                    conflict_type = "numerical_disagreement"
                    detail = (
                        f"Conflicting month/date references on shared topic ({', '.join(sorted(shared)[:4])}): "
                        f"{chunk_a.doc_name} p.{chunk_a.page_number} states {sorted(months_a)}, "
                        f"whereas {chunk_b.doc_name} p.{chunk_b.page_number} states {sorted(months_b)}."
                    )
                elif (
                    pol_a is not None
                    and pol_b is not None
                    and pol_a != pol_b
                    and len(shared) >= 2
                    and overlap_ratio >= 0.5
                ):
                    conflict_type = "polarity_disagreement"
                    detail = (
                        f"Conflicting policy/rule polarity on shared topic ({', '.join(sorted(shared)[:4])}): "
                        f"{chunk_a.doc_name} p.{chunk_a.page_number} ({pol_a}) vs "
                        f"{chunk_b.doc_name} p.{chunk_b.page_number} ({pol_b})."
                    )

                if conflict_type is None:
                    continue

                pair_key = tuple(sorted([chunk_a.chunk_id, chunk_b.chunk_id]) + [conflict_type])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)  # type: ignore[arg-type]

                qualifier_note = _detect_qualifier_note(sent_a, sent_b)
                if qualifier_note:
                    detail = f"{detail} [{qualifier_note}]"

                note_a = (meta_map.get(chunk_a.doc_id) or chunk_a.metadata or {}).get(
                    "page_numbering_note"
                )
                note_b = (meta_map.get(chunk_b.doc_id) or chunk_b.metadata or {}).get(
                    "page_numbering_note"
                )
                conflict_obj = DocumentConflict(
                    conflict_type=conflict_type,
                    doc_a_name=chunk_a.doc_name,
                    page_a=chunk_a.page_number,
                    chunk_id_a=chunk_a.chunk_id,
                    passage_a=sent_a,
                    doc_b_name=chunk_b.doc_name,
                    page_b=chunk_b.page_number,
                    chunk_id_b=chunk_b.chunk_id,
                    passage_b=sent_b,
                    shared_topics=sorted(shared),
                    description=detail,
                    qualifier_note=qualifier_note,
                    page_note_a=str(note_a) if note_a else None,
                    page_note_b=str(note_b) if note_b else None,
                )

                if query_topics is not None and not (shared & query_topics):
                    incidental_conflicts.append(conflict_obj)
                else:
                    conflicts.append(conflict_obj)

        if not conflicts:
            return ContradictionReport(
                has_contradictions=False,
                conflicts=[],
                incidental_conflicts=incidental_conflicts,
                summary="No query-relevant contradictions detected across retrieved passages.",
            )

        summary = (
            f"Detected {len(conflicts)} contradiction(s) across retrieved passages. "
            "Both conflicting sources are preserved without assuming either is authoritative."
        )
        return ContradictionReport(
            has_contradictions=True,
            conflicts=conflicts,
            incidental_conflicts=incidental_conflicts,
            summary=summary,
        )
