"""Regression tests for auditable soft deletion."""
from memorymesh.models import IngestionRequest, MemoryStatus, SourceType


def test_soft_delete_preserves_record_and_hides_it_from_retrieval_and_graph(mesh):
    result = mesh.ingest(
        IngestionRequest(
            content="Project Orion uses Redis in production.",
            source_id="doc:orion",
            source_type=SourceType.AUTHORITATIVE_DOC,
        )
    )
    memory_id = result.memory.id
    assert memory_id in mesh.graph.graph

    assert mesh.delete_memory(memory_id) is True

    stored = mesh.db.get_memory(memory_id)
    assert stored is not None
    assert stored.status == MemoryStatus.DELETED
    assert stored.metadata.get("deleted_at")
    assert memory_id not in mesh.graph.graph

    audit = mesh.db.list_audit_events(limit=10)
    assert any(event["action"] == "SOFT_DELETE" and event["memory_id"] == memory_id for event in audit)

    query = mesh.query("What database does Project Orion use in production?")
    assert all(hit.memory.id != memory_id for hit in query.hits)
    assert mesh.delete_memory(memory_id) is False
