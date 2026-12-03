"""Configuration management for MemoryMesh."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class MemoryMeshConfig:
    """Runtime settings for MemoryMesh storage, LLM, embeddings, and decision rules."""

    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MEMORYMESH_DATA_DIR", "./data"))
    )
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("MEMORYMESH_DB_PATH", "./data/memorymesh.db"))
    )
    use_ollama: bool = field(default_factory=lambda: _env_bool("MEMORYMESH_USE_OLLAMA", True))
    ollama_url: str = field(
        default_factory=lambda: os.getenv("MEMORYMESH_OLLAMA_URL", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("MEMORYMESH_OLLAMA_MODEL", "qwen2.5:1.5b")
    )
    ollama_timeout: float = field(
        default_factory=lambda: _env_float("MEMORYMESH_OLLAMA_TIMEOUT", 8.0)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("MEMORYMESH_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    local_models_only: bool = field(
        default_factory=lambda: _env_bool("MEMORYMESH_LOCAL_MODELS_ONLY", True)
    )
    similarity_duplicate_threshold: float = field(
        default_factory=lambda: _env_float("MEMORYMESH_SIMILARITY_DUPLICATE_THRESHOLD", 0.92)
    )
    similarity_candidate_threshold: float = field(
        default_factory=lambda: _env_float("MEMORYMESH_SIMILARITY_CANDIDATE_THRESHOLD", 0.48)
    )
    reject_reliability_threshold: float = field(
        default_factory=lambda: _env_float("MEMORYMESH_REJECT_RELIABILITY_THRESHOLD", 0.35)
    )
    review_confidence_threshold: float = field(
        default_factory=lambda: _env_float("MEMORYMESH_REVIEW_CONFIDENCE_THRESHOLD", 0.55)
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("MEMORYMESH_LOG_LEVEL", "INFO")
    )

    @classmethod
    def in_memory(cls) -> MemoryMeshConfig:
        """Create an isolated in-memory configuration for fast tests and benchmarks."""
        return cls(
            data_dir=Path("."),
            db_path=Path(":memory:"),
            use_ollama=False,
            local_models_only=True,
        )
