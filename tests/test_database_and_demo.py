"""Tests for SQLite persistence across restarts and the 10-step hackathon demo."""

from memorymesh.config import MemoryMeshConfig
from memorymesh.demo import run_hackathon_demo
from memorymesh.engine import MemoryMesh
from memorymesh.models import IngestionRequest, SourceType


def test_sqlite_persistence_survives_reload(tmp_path):
    db_file = tmp_path / "persist.db"
    cfg = MemoryMeshConfig(data_dir=tmp_path, db_path=db_file, use_ollama=False)

    mesh1 = MemoryMesh(cfg)
    mesh1.ingest(
        IngestionRequest(
            content="Server A uses Python 3.12 in production.",
            source_id="audit:1",
            source_type=SourceType.SYSTEM_AUDIT,
        )
    )
    mesh1.close()

    mesh2 = MemoryMesh(cfg)
    res = mesh2.query("What Python version does Server A use in production?")
    assert res.hits
    assert "3.12" in res.hits[0].memory.claim.value
    mesh2.close()


def test_hackathon_demo_runs_and_resets(mesh):
    steps = run_hackathon_demo(mesh=mesh, reset_first=True)
    assert len(steps) == 10
    stats = mesh.stats()
    assert stats["total_memories"] >= 7
    assert stats["unresolved_conflicts"] == 0  # resolved in step 8
    assert stats["pending_dependency_impacts"] >= 1

    mesh.reset()
    assert mesh.stats()["total_memories"] == 0
