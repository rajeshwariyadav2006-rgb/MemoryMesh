"""Tests for context- and time-aware hybrid memory retrieval."""

from datetime import datetime, timezone

from memorymesh.models import IngestionRequest, SourceType


def test_temporal_and_context_aware_retrieval(mesh):
    t1 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 1, tzinfo=timezone.utc)

    mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in production.",
            source_id="audit:1",
            source_type=SourceType.SYSTEM_AUDIT,
            valid_from=t1,
        )
    )
    mesh.ingest(
        IngestionRequest(
            content="Server A migrated to Python 3.12 in production because Python 3.10 reached EOL.",
            source_id="doc:rel",
            source_type=SourceType.AUTHORITATIVE_DOC,
            valid_from=t2,
        )
    )
    mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in testing.",
            source_id="qa:alice",
            source_type=SourceType.USER_EXPLICIT,
        )
    )

    # Current production truth must NOT return Python 3.10
    curr = mesh.query("What Python version does Server A currently use in production?")
    assert curr.hits
    assert "3.12" in curr.hits[0].memory.claim.value

    # Testing context query must return Python 3.10
    test_res = mesh.query("What Python version is used in testing?", context={"environment": "testing"})
    assert test_res.hits
    assert "3.10" in test_res.hits[0].memory.claim.value

    # Historical query must recover Python 3.10
    prev = mesh.query("What version did Server A use previously?")
    assert prev.hits
    assert "3.10" in prev.hits[0].memory.claim.value

    # Point-in-time query in mid-2025 must return Python 3.10
    as_of_2025 = mesh.query(
        "What Python version does Server A use in production?",
        context={"environment": "production"},
        as_of=datetime(2025, 6, 15, tzinfo=timezone.utc),
    )
    assert as_of_2025.hits
    assert "3.10" in as_of_2025.hits[0].memory.claim.value

    # Rationale & Provenance questions
    why_res = mesh.query("Why was Server A Python version changed?")
    assert "eol" in why_res.answer.lower()

    who_res = mesh.query("Who provided the latest information about Server A?")
    assert "doc:rel" in who_res.answer

    # Unknown topic communicates uncertainty
    unknown = mesh.query("What database does Quantum Billing Rocket use?")
    assert "insufficient evidence" in unknown.answer.lower()
