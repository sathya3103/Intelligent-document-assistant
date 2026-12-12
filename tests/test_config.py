"""Tests for centralized configuration validation and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import AppConfig


def test_config_rejects_overlap_greater_or_equal_chunk_size(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        AppConfig(
            data_dir=tmp_path / "data",
            chunk_size=200,
            chunk_overlap=200,
        )


def test_config_persists_and_reloads_runtime_settings(tmp_path: Path) -> None:
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        vectordb_dir=tmp_path / "vectordb",
        logs_dir=tmp_path / "logs",
        chunk_size=450,
        chunk_overlap=75,
        chunking_strategy="structure_aware",
    )
    saved_path = cfg.save_runtime_settings()
    assert saved_path.exists()

    reloaded = AppConfig.load_with_overrides(saved_path)
    assert reloaded.chunk_size == 450
    assert reloaded.chunk_overlap == 75
    assert reloaded.chunking_strategy == "structure_aware"
