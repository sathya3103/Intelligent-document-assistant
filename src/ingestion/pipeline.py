"""End-to-end document ingestion orchestrator linking validation, chunking, embeddings, ChromaDB, and registry."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.ingestion.chunker import ChunkingStrategy, DocumentChunker
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.models import (
    DocumentExtractionError,
    DocumentValidationError,
    DuplicateDocumentError,
)
from src.utils.helpers import compute_sha256_bytes, compute_sha256_file, sanitize_filename
from src.utils.logging_config import get_logger
from src.vectorstore.chroma_manager import ChromaManager
from src.vectorstore.document_registry import DocumentRecord, DocumentRegistry

logger = get_logger("ingestion.pipeline")


@dataclass(slots=True)
class IngestionResult:
    """Outcome summary for a single document ingestion or re-indexing operation."""

    doc_id: str
    doc_name: str
    status: str  # "indexed" | "duplicate" | "failed"
    page_count: int = 0
    chunk_count: int = 0
    message: str = ""
    record: DocumentRecord | None = None


class IngestionPipeline:
    """Coordinates document validation, extraction, chunking, embedding, and persistence."""

    def __init__(
        self,
        config: AppConfig,
        loader: DocumentLoader | None = None,
        embedding_engine: EmbeddingEngine | None = None,
        chroma_manager: ChromaManager | None = None,
        registry: DocumentRegistry | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_directories()

        self.loader = loader or DocumentLoader(
            allowed_extensions=config.allowed_extensions,
            max_file_size_mb=config.max_file_size_mb,
        )
        self.embedding_engine = embedding_engine or EmbeddingEngine(
            model_name=config.embedding_model,
            batch_size=config.embedding_batch_size,
            device=config.embedding_device,
        )
        self.chroma_manager = chroma_manager or ChromaManager(
            persist_dir=config.vectordb_dir,
            collection_name=config.chroma_collection_name,
        )
        assert config.registry_db_path is not None
        self.registry = registry or DocumentRegistry(db_path=config.registry_db_path)

    def save_uploaded_bytes(self, filename: str, content: bytes) -> Path:
        """Persist uploaded file bytes safely inside the configured uploads directory."""
        safe_name = sanitize_filename(filename)
        digest = compute_sha256_bytes(content)[:10] if content else uuid.uuid4().hex[:10]
        target = self.config.upload_dir / f"{digest}_{safe_name}"
        target.write_bytes(content)
        return target

    def ingest_file(
        self,
        file_path: Path,
        doc_name: str | None = None,
        strategy: ChunkingStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        raise_on_error: bool = False,
        raise_on_duplicate: bool = False,
    ) -> IngestionResult:
        """Validate, deduplicate, extract, chunk, embed, and persistently store a document."""
        path = Path(file_path)
        resolved_name = sanitize_filename(doc_name or path.name)
        active_strategy: ChunkingStrategy = strategy or self.config.chunking_strategy
        active_size = chunk_size or self.config.chunk_size
        active_overlap = chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap

        try:
            self.loader.validate_file(path)
        except DocumentValidationError as err:
            logger.warning("Validation failed for '%s': %s", resolved_name, err)
            failed_record = self._record_failure(
                doc_name=resolved_name,
                file_path=path,
                error_message=str(err),
                strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
            )
            if raise_on_error:
                raise
            return IngestionResult(
                doc_id=failed_record.doc_id,
                doc_name=resolved_name,
                status="failed",
                message=str(err),
                record=failed_record,
            )

        file_hash = compute_sha256_file(path)
        existing = self.registry.find_active_by_hash(file_hash)
        if existing is not None:
            msg = (
                f"Duplicate document detected: '{resolved_name}' matches already indexed "
                f"'{existing.doc_name}' (doc_id={existing.doc_id})."
            )
            logger.info(msg)
            if raise_on_duplicate or raise_on_error:
                raise DuplicateDocumentError(msg, existing_doc_id=existing.doc_id)
            return IngestionResult(
                doc_id=existing.doc_id,
                doc_name=existing.doc_name,
                status="duplicate",
                page_count=existing.page_count,
                chunk_count=existing.chunk_count,
                message=msg,
                record=existing,
            )

        loaded_doc_id: str | None = None
        try:
            loaded = self.loader.load(path, doc_name=resolved_name)
            loaded_doc_id = loaded.doc_id

            chunker = DocumentChunker(
                strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
                separators=self.config.chunk_separators,
            )
            chunks = chunker.chunk_document(loaded)
            if not chunks:
                raise DocumentExtractionError(
                    f"Document '{resolved_name}' produced 0 text chunks after cleaning."
                )

            embeddings = self.embedding_engine.embed_texts([chunk.text for chunk in chunks])
            self.chroma_manager.add_chunks(
                chunks=chunks,
                embeddings=embeddings,
                batch_size=self.config.embedding_batch_size,
            )

            record = DocumentRecord(
                doc_id=loaded.doc_id,
                doc_name=loaded.doc_name,
                file_hash=loaded.file_hash,
                file_type=loaded.file_type,
                file_path=str(loaded.file_path),
                size_bytes=loaded.size_bytes,
                page_count=loaded.page_count,
                chunk_count=len(chunks),
                chunking_strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
                status="indexed",
                error_message="",
                metadata=loaded.metadata,
            )
            self.registry.upsert_document(record)
            msg = (
                f"Indexed '{loaded.doc_name}' ({loaded.page_count} pages, "
                f"{len(chunks)} chunks via {active_strategy})."
            )
            logger.info(msg)
            return IngestionResult(
                doc_id=loaded.doc_id,
                doc_name=loaded.doc_name,
                status="indexed",
                page_count=loaded.page_count,
                chunk_count=len(chunks),
                message=msg,
                record=record,
            )

        except Exception as err:
            if loaded_doc_id:
                self.chroma_manager.delete_document_chunks(loaded_doc_id)
            logger.exception("Failed to ingest '%s': %s", resolved_name, err)
            failed_record = self._record_failure(
                doc_name=resolved_name,
                file_path=path,
                error_message=str(err),
                file_hash=file_hash,
                strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
            )
            if raise_on_error:
                raise
            return IngestionResult(
                doc_id=failed_record.doc_id,
                doc_name=resolved_name,
                status="failed",
                message=str(err),
                record=failed_record,
            )

    def delete_document(self, doc_id: str, delete_source_file: bool = False) -> bool:
        """Delete a document's vectors from ChromaDB and its record from the registry."""
        record = self.registry.get_document(doc_id)
        if record is None:
            return False

        self.chroma_manager.delete_document_chunks(doc_id)
        removed = self.registry.delete_document(doc_id)

        if delete_source_file and record.file_path:
            source = Path(record.file_path)
            try:
                if source.exists() and self.config.upload_dir.resolve() in source.resolve().parents:
                    source.unlink()
            except OSError as err:
                logger.warning("Could not delete source file '%s': %s", source, err)

        logger.info("Deleted document '%s' (doc_id=%s).", record.doc_name, doc_id)
        return removed

    def reindex_document(
        self,
        doc_id: str,
        strategy: ChunkingStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResult:
        """Re-chunk and re-embed an already registered document using updated settings."""
        existing = self.registry.get_document(doc_id)
        if existing is None:
            raise DocumentValidationError(f"Cannot re-index unknown doc_id '{doc_id}'.")

        source_path = Path(existing.file_path)
        if not source_path.exists():
            raise DocumentValidationError(
                f"Original file for '{existing.doc_name}' no longer exists at '{source_path}'."
            )

        active_strategy: ChunkingStrategy = strategy or self.config.chunking_strategy
        active_size = chunk_size or self.config.chunk_size
        active_overlap = chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap

        loaded = self.loader.load(source_path, doc_name=existing.doc_name)
        loaded.doc_id = existing.doc_id  # Preserve doc_id across re-indexing
        loaded.metadata["doc_id"] = existing.doc_id

        chunker = DocumentChunker(
            strategy=active_strategy,
            chunk_size=active_size,
            chunk_overlap=active_overlap,
            separators=self.config.chunk_separators,
        )
        chunks = chunker.chunk_document(loaded)
        if not chunks:
            raise DocumentExtractionError(
                f"Re-indexing '{existing.doc_name}' produced 0 chunks."
            )

        embeddings = self.embedding_engine.embed_texts([chunk.text for chunk in chunks])
        try:
            self.chroma_manager.delete_document_chunks(existing.doc_id)
            self.chroma_manager.add_chunks(
                chunks=chunks,
                embeddings=embeddings,
                batch_size=self.config.embedding_batch_size,
            )

            updated_record = DocumentRecord(
                doc_id=existing.doc_id,
                doc_name=existing.doc_name,
                file_hash=loaded.file_hash,
                file_type=loaded.file_type,
                file_path=str(source_path),
                size_bytes=loaded.size_bytes,
                page_count=loaded.page_count,
                chunk_count=len(chunks),
                chunking_strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
                status="indexed",
                error_message="",
                metadata=loaded.metadata,
            )
            self.registry.upsert_document(updated_record)
        except Exception as err:
            self.chroma_manager.delete_document_chunks(existing.doc_id)
            failed_record = DocumentRecord(
                doc_id=existing.doc_id,
                doc_name=existing.doc_name,
                file_hash=existing.file_hash,
                file_type=existing.file_type,
                file_path=existing.file_path,
                size_bytes=existing.size_bytes,
                page_count=0,
                chunk_count=0,
                chunking_strategy=active_strategy,
                chunk_size=active_size,
                chunk_overlap=active_overlap,
                status="failed",
                error_message=f"Re-indexing failed: {err}",
                metadata=existing.metadata,
            )
            self.registry.upsert_document(failed_record)
            raise

        msg = (
            f"Re-indexed '{existing.doc_name}' ({len(chunks)} chunks via {active_strategy}, "
            f"size={active_size}, overlap={active_overlap})."
        )
        logger.info(msg)
        return IngestionResult(
            doc_id=existing.doc_id,
            doc_name=existing.doc_name,
            status="indexed",
            page_count=loaded.page_count,
            chunk_count=len(chunks),
            message=msg,
            record=updated_record,
        )

    def verify_store_consistency(self) -> dict[str, object]:
        """Compare SQLite DocumentRegistry indexed records against ChromaDB chunks."""
        indexed_records = self.registry.list_documents(status="indexed")
        registry_doc_ids = {rec.doc_id for rec in indexed_records}
        registry_chunks = sum(rec.chunk_count for rec in indexed_records)

        chroma_chunks_list = self.chroma_manager.get_all_chunks()
        chroma_doc_ids = {
            str(item.get("metadata", {}).get("doc_id", ""))
            for item in chroma_chunks_list
            if item.get("metadata", {}).get("doc_id")
        }
        chroma_count = len(chroma_chunks_list)

        return {
            "is_consistent": (registry_doc_ids == chroma_doc_ids and registry_chunks == chroma_count),
            "registry_doc_ids": sorted(registry_doc_ids),
            "chroma_doc_ids": sorted(chroma_doc_ids),
            "registry_chunk_count": registry_chunks,
            "chroma_chunk_count": chroma_count,
            "orphan_chroma_docs": sorted(chroma_doc_ids - registry_doc_ids),
            "missing_chroma_docs": sorted(registry_doc_ids - chroma_doc_ids),
        }

    def _record_failure(
        self,
        doc_name: str,
        file_path: Path,
        error_message: str,
        strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        file_hash: str = "",
    ) -> DocumentRecord:
        size_bytes = file_path.stat().st_size if file_path.exists() and file_path.is_file() else 0
        failed = DocumentRecord(
            doc_id=f"failed_{uuid.uuid4().hex[:12]}",
            doc_name=doc_name,
            file_hash=file_hash,
            file_type=file_path.suffix.lower().lstrip(".") or "unknown",
            file_path=str(file_path),
            size_bytes=size_bytes,
            page_count=0,
            chunk_count=0,
            chunking_strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            status="failed",
            error_message=error_message,
        )
        self.registry.upsert_document(failed)
        return failed
