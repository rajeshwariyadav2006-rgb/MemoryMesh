"""Shared Pytest fixtures for MemoryMesh."""

from __future__ import annotations

import pytest

from memorymesh.config import MemoryMeshConfig
from memorymesh.engine import MemoryMesh


@pytest.fixture
def mesh() -> MemoryMesh:
    """Isolated in-memory MemoryMesh engine for unit and integration tests."""
    instance = MemoryMesh(MemoryMeshConfig.in_memory())
    yield instance
    instance.close()
