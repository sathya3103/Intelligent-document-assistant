"""Text cleaning and normalization utilities for extracted document text."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def clean_text(text: str) -> str:
    """Normalize Unicode, remove extraction artifacts, and tidy whitespace."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)

    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        collapsed = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(collapsed)

    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def remove_repeated_headers_footers(pages: list[str], min_pages: int = 3) -> list[str]:
    """Strip identical short top/bottom lines that repeat across most pages."""
    if len(pages) < min_pages:
        return pages

    top_lines: Counter[str] = Counter()
    bottom_lines: Counter[str] = Counter()

    split_pages: list[list[str]] = []
    for page in pages:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        split_pages.append(lines)
        if lines:
            if len(lines[0]) <= 80:
                top_lines[lines[0]] += 1
            if len(lines[-1]) <= 80 and len(lines) > 1:
                bottom_lines[lines[-1]] += 1

    threshold = max(min_pages, int(len(pages) * 0.6))
    repeated_tops = {line for line, count in top_lines.items() if count >= threshold}
    repeated_bottoms = {line for line, count in bottom_lines.items() if count >= threshold}

    if not repeated_tops and not repeated_bottoms:
        return pages

    cleaned_pages: list[str] = []
    for lines in split_pages:
        filtered = list(lines)
        if filtered and filtered[0] in repeated_tops:
            filtered = filtered[1:]
        if filtered and filtered[-1] in repeated_bottoms:
            filtered = filtered[:-1]
        cleaned_pages.append("\n".join(filtered).strip())
    return cleaned_pages
