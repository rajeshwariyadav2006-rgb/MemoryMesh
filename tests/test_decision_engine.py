"""Tests for all 7 Core Memory Decision Engine outcomes."""

from memorymesh.models import DecisionType, IngestionRequest, MemoryStatus, SourceType


def test_all_seven_decisions(mesh):
    # 1. ADD
    d_add = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in production.",
            source_id="audit:1",
            source_type=SourceType.SYSTEM_AUDIT,
        )
    )
    assert d_add.decision == DecisionType.ADD
    assert d_add.memory is not None

    # 2. DUPLICATE (with distinct source corroboration)
    d_dup = mesh.ingest(
        IngestionRequest(
            content="In production, Server A runs Python 3.10.",
            source_id="tool:datadog",
            source_type=SourceType.TOOL_OBSERVATION,
        )
    )
    assert d_dup.decision == DecisionType.DUPLICATE
    refreshed = mesh.db.get_memory(d_add.memory.id)
    assert refreshed is not None
    assert "tool:datadog" in refreshed.provenance.corroborated_by

    # 3. UPDATE (preserving historical record)
    d_upd = mesh.ingest(
        IngestionRequest(
            content="Server A migrated to Python 3.12 in production because Python 3.10 reached EOL.",
            source_id="doc:release",
            source_type=SourceType.AUTHORITATIVE_DOC,
        )
    )
    assert d_upd.decision == DecisionType.UPDATE
    old_mem = mesh.db.get_memory(d_add.memory.id)
    assert old_mem is not None
    assert old_mem.status == MemoryStatus.HISTORICAL
    assert old_mem.temporal.superseded_by == d_upd.memory.id

    # 4. COEXIST (distinct context)
    d_coex = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in testing.",
            source_id="qa:alice",
            source_type=SourceType.USER_EXPLICIT,
        )
    )
    assert d_coex.decision == DecisionType.COEXIST

    # 5. REJECT (unreliable rumor against trusted fact)
    d_rej = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 2.7 in production.",
            source_id="chat:anonymous_rumor",
            source_type=SourceType.RUMOR,
        )
    )
    assert d_rej.decision == DecisionType.REJECT

    # 6. NEEDS_REVIEW (hedged / ambiguous claim)
    d_rev = mesh.ingest(
        IngestionRequest(
            content="Maybe Server A uses Redis for caching in production.",
            source_id="agent:planner",
            source_type=SourceType.AGENT_INFERENCE,
        )
    )
    assert d_rev.decision == DecisionType.NEEDS_REVIEW
    assert d_rev.requires_human_review is True

    # 7. CONFLICT (simultaneous incompatible claim in same context)
    d_conf = mesh.ingest(
        IngestionRequest(
            content="Server A currently uses Python 3.9 in production.",
            source_id="ops:bob",
            source_type=SourceType.USER_EXPLICIT,
        )
    )
    assert d_conf.decision == DecisionType.CONFLICT
    assert len(d_conf.contradictions) == 1

    # Manual conflict resolution restores single active truth
    resolved = mesh.resolve_conflict(d_conf.contradictions[0].id, "keep_existing")
    assert resolved.status == "resolved_keep_existing"
    assert mesh.db.get_memory(d_upd.memory.id).status == MemoryStatus.ACTIVE
    assert mesh.db.get_memory(d_conf.memory.id).status == MemoryStatus.REJECTED


def test_preview_does_not_mutate_store(mesh):
    req = IngestionRequest(content="API Gateway uses Kong.", source_id="doc:1", source_type=SourceType.AUTHORITATIVE_DOC)
    preview = mesh.preview_ingest(req)
    assert preview.committed is False
    assert preview.decision == DecisionType.ADD
    assert len(mesh.db.list_memories()) == 0

    committed = mesh.commit_decision(preview)
    assert committed.committed is True
    assert len(mesh.db.list_memories()) == 1
