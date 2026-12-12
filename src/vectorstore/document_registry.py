"""SQLite-backed persistent document registry for deduplication and lifecycle tracking."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DocumentRecord:
    """Persisted metadata and indexing state for a single document."""

    doc_id: str
    doc_name: str
    file_hash: str
    file_type: str
    file_path: str
    size_bytes: int
    page_count: int
    chunk_count: int
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    status: str  # "indexed" | "failed"
    error_message: str = ""
    indexed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentRegistry:
    """Manages persistent document records, duplicate hash checks, and search."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT NOT NULL DEFAULT '',
                    indexed_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_hash_status ON documents (file_hash, status)"
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            doc_name=row["doc_name"],
            file_hash=row["file_hash"],
            file_type=row["file_type"],
            file_path=row["file_path"],
            size_bytes=row["size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            chunking_strategy=row["chunking_strategy"],
            chunk_size=row["chunk_size"],
            chunk_overlap=row["chunk_overlap"],
            status=row["status"],
            error_message=row["error_message"],
            indexed_at=row["indexed_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def upsert_document(self, record: DocumentRecord) -> None:
        """Insert or update a document record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, doc_name, file_hash, file_type, file_path,
                    size_bytes, page_count, chunk_count, chunking_strategy,
                    chunk_size, chunk_overlap, status, error_message,
                    indexed_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    doc_name = excluded.doc_name,
                    file_hash = excluded.file_hash,
                    file_type = excluded.file_type,
                    file_path = excluded.file_path,
                    size_bytes = excluded.size_bytes,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    chunking_strategy = excluded.chunking_strategy,
                    chunk_size = excluded.chunk_size,
                    chunk_overlap = excluded.chunk_overlap,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    indexed_at = excluded.indexed_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    record.doc_id,
                    record.doc_name,
                    record.file_hash,
                    record.file_type,
                    record.file_path,
                    record.size_bytes,
                    record.page_count,
                    record.chunk_count,
                    record.chunking_strategy,
                    record.chunk_size,
                    record.chunk_overlap,
                    record.status,
                    record.error_message,
                    record.indexed_at,
                    json.dumps(record.metadata),
                ),
            )
            conn.commit()

    def find_active_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Return an already-indexed document matching the given SHA-256 hash."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status = 'indexed' LIMIT 1",
                (file_hash,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Fetch a document record by its doc_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ? LIMIT 1",
                (doc_id,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_documents(
        self,
        status: str | None = None,
        search_query: str | None = None,
    ) -> list[DocumentRecord]:
        """List documents ordered by most recently indexed, with optional filters."""
        query = "SELECT * FROM documents WHERE 1=1"
        params: list[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if search_query:
            query += " AND (LOWER(doc_name) LIKE ? OR LOWER(file_type) LIKE ?)"
            pattern = f"%{search_query.strip().lower()}%"
            params.extend([pattern, pattern])
        query += " ORDER BY indexed_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_record(row) for row in rows]

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document record by doc_id. Returns True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_stats(self) -> dict[str, int]:
        """Return aggregate counts across indexed and failed documents."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(CASE WHEN status = 'indexed' THEN 1 END) AS indexed_docs,
                    COUNT(CASE WHEN status = 'failed' THEN 1 END) AS failed_docs,
                    COALESCE(SUM(CASE WHEN status = 'indexed' THEN chunk_count ELSE 0 END), 0) AS total_chunks,
                    COALESCE(SUM(CASE WHEN status = 'indexed' THEN page_count ELSE 0 END), 0) AS total_pages
                FROM documents
                """
            ).fetchone()
            return {
                "indexed_docs": int(row["indexed_docs"] or 0),
                "failed_docs": int(row["failed_docs"] or 0),
                "total_chunks": int(row["total_chunks"] or 0),
                "total_pages": int(row["total_pages"] or 0),
            }
