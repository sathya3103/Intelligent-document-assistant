"""Common helper functions for hashing, filenames, and resource diagnostics."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import BinaryIO

import psutil


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: Path, chunk_size: int = 65536) -> str:
    """Stream-compute SHA-256 hex digest for a file on disk."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def compute_sha256_stream(stream: BinaryIO, chunk_size: int = 65536) -> str:
    """Compute SHA-256 from a binary stream without losing its read position."""
    pos = stream.tell()
    stream.seek(0)
    hasher = hashlib.sha256()
    while block := stream.read(chunk_size):
        hasher.update(block)
    stream.seek(pos)
    return hasher.hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip path traversal components and unsafe characters from a filename."""
    base = Path(filename).name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base)
    cleaned = cleaned.strip(". ")
    return cleaned or "uploaded_document"


def get_process_memory_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    process = psutil.Process()
    return round(process.memory_info().rss / (1024 * 1024), 2)
