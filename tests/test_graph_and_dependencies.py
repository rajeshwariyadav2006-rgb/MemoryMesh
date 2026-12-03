"""Tests for NetworkX Knowledge Graph and Dependency Intelligence."""

from memorymesh.models import (
    DecisionType,
    GraphEdgeType,
    GraphNodeType,
    IngestionRequest,
    SourceType,
)


def test_dependency_cascade_flags_dependent_memories(mesh):
    d_proj = mesh.ingest(
        IngestionRequest(
            content="Project Alpha uses PostgreSQL.",
            source_id="doc:arch",
            source_type=SourceType.AUTHORITATIVE_DOC,
        )
    )
    d_rep = mesh.ingest(
        IngestionRequest(
            content="Reporting Service depends on PostgreSQL.",
            source_id="doc:svc",
            source_type=SourceType.AUTHORITATIVE_DOC,
            context={"project": "project alpha"},
            depends_on=[d_proj.memory.id],
        )
    )
    assert d_rep.decision == DecisionType.ADD

    # Change Project Alpha database -> MongoDB
    d_mig = mesh.ingest(
        IngestionRequest(
            content="Project Alpha migrated database to MongoDB for scale.",
            source_id="doc:adr2",
            source_type=SourceType.AUTHORITATIVE_DOC,
        )
    )
    assert d_mig.decision == DecisionType.UPDATE
    assert len(d_mig.dependency_impacts) >= 1
    assert any(i.dependent_memory_id == d_rep.memory.id for i in d_mig.dependency_impacts)

    # Never silently overwrite the dependent memory!
    dep_mem = mesh.db.get_memory(d_rep.memory.id)
    assert dep_mem is not None
    assert dep_mem.claim.value == "PostgreSQL"
    assert dep_mem.metadata.get("needs_reevaluation") is True


def test_knowledge_graph_contains_required_node_and_edge_types(mesh):
    mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in production.",
            source_id="audit:1",
            source_type=SourceType.SYSTEM_AUDIT,
        )
    )
    mesh.ingest(
        IngestionRequest(
            content="Server A migrated to Python 3.12 in production because Python 3.10 reached EOL.",
            source_id="doc:rel",
            source_type=SourceType.AUTHORITATIVE_DOC,
        )
    )
    mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in testing.",
            source_id="qa:1",
            source_type=SourceType.USER_EXPLICIT,
        )
    )

    summary = mesh.graph.summary()
    node_types = set(summary["nodes_by_type"].keys())
    edge_types = set(summary["edges_by_type"].keys())

    assert GraphNodeType.MEMORY.value in node_types
    assert GraphNodeType.ENTITY.value in node_types
    assert GraphNodeType.SOURCE.value in node_types
    assert GraphNodeType.CONTEXT.value in node_types
    assert GraphNodeType.EVENT.value in node_types

    assert GraphEdgeType.HAS_ATTRIBUTE.value in edge_types
    assert GraphEdgeType.SUPPORTED_BY.value in edge_types
    assert GraphEdgeType.SUPERSEDED_BY.value in edge_types
    assert GraphEdgeType.COEXISTS_WITH.value in edge_types
    assert GraphEdgeType.BELONGS_TO.value in edge_types
