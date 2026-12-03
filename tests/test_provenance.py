"""Tests for provenance tracking, corroboration, challenges, and confidence dimensions."""

from memorymesh.models import (
    Claim,
    MemoryNode,
    MemoryStatus,
    SourceType,
    VerificationStatus,
)
from memorymesh.provenance import ProvenanceTracker


def test_provenance_reliability_and_corroboration():
    tracker = ProvenanceTracker()
    prov = tracker.build_provenance(
        original_statement="Server A uses Python 3.12.",
        source_id="ops:alice",
        source_type=SourceType.USER_EXPLICIT,
        extraction_confidence=0.90,
    )
    dims = tracker.compute_confidence_dimensions(prov)
    mem = MemoryNode(
        content="Server A uses Python 3.12.",
        claim=Claim(subject="Server A", attribute="python_version", value="Python 3.12"),
        provenance=prov,
        confidence=dims.overall_confidence,
        confidence_dimensions=dims,
    )
    initial_conf = mem.confidence

    added = tracker.add_supporting_evidence(
        mem,
        source_id="audit:ansible",
        source_type=SourceType.SYSTEM_AUDIT,
        statement="Ansible confirmed Python 3.12.",
    )
    assert added is True
    assert mem.confidence > initial_conf
    assert mem.provenance.verification_status == VerificationStatus.VERIFIED
    assert len(mem.provenance.supporting_evidence) == 2


def test_challenging_evidence_lowers_confidence():
    tracker = ProvenanceTracker()
    prov = tracker.build_provenance(
        original_statement="Order API uses MySQL.",
        source_id="doc:1",
        source_type=SourceType.AUTHORITATIVE_DOC,
        extraction_confidence=0.90,
    )
    dims = tracker.compute_confidence_dimensions(prov)
    mem = MemoryNode(
        content="Order API uses MySQL.",
        claim=Claim(subject="Order API", attribute="database", value="MySQL"),
        provenance=prov,
        confidence=dims.overall_confidence,
        confidence_dimensions=dims,
        status=MemoryStatus.CONTESTED,
    )
    before = mem.confidence
    tracker.add_challenging_evidence(
        mem,
        source_id="tool:scanner",
        source_type=SourceType.TOOL_OBSERVATION,
        statement="Order API uses DynamoDB.",
    )
    assert mem.confidence < before
    assert mem.provenance.verification_status == VerificationStatus.DISPUTED
    assert "tool:scanner" in mem.provenance.challenged_by
