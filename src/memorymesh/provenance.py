"""Provenance, source reliability, evidence, and confidence tracker for MemoryMesh."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from memorymesh.models import (
    ConfidenceDimensions,
    EvidenceItem,
    MemoryNode,
    MemoryStatus,
    Provenance,
    SourceType,
    VerificationStatus,
    utc_now,
)

SOURCE_TRUST_DEFAULTS: dict[SourceType, float] = {
    SourceType.SYSTEM_AUDIT: 0.96,
    SourceType.AUTHORITATIVE_DOC: 0.92,
    SourceType.USER_EXPLICIT: 0.84,
    SourceType.TOOL_OBSERVATION: 0.80,
    SourceType.AGENT_INFERENCE: 0.56,
    SourceType.RUMOR: 0.25,
    SourceType.UNVERIFIED: 0.28,
}


@dataclass
class AuditEvent:
    """Immutable audit log entry for provenance and resolution events."""

    timestamp: datetime
    action: str
    memory_id: str
    source_id: str
    detail: str


class ProvenanceTracker:
    """Tracks source reliability, evidence corroboration/challenges, and confidence."""

    def __init__(self) -> None:
        self._source_overrides: dict[str, float] = {}
        self._audit_log: list[AuditEvent] = []

    def register_source(self, source_id: str, reliability: float) -> None:
        """Override baseline reliability for a specific source identifier."""
        self._source_overrides[source_id] = round(max(0.0, min(1.0, reliability)), 4)

    def get_reliability(self, source_id: str, source_type: SourceType) -> float:
        """Resolve baseline reliability for a source_id and source_type."""
        if source_id in self._source_overrides:
            return self._source_overrides[source_id]
        lowered = source_id.strip().lower()
        if any(tag in lowered for tag in ("rumor", "gossip", "untrusted", "anon", "bot_guess")):
            return min(SOURCE_TRUST_DEFAULTS.get(source_type, 0.5), 0.28)
        return SOURCE_TRUST_DEFAULTS.get(source_type, 0.5)

    def build_provenance(
        self,
        original_statement: str,
        source_id: str,
        source_type: SourceType,
        extraction_confidence: float,
        source_timestamp: Optional[datetime] = None,
        derived_from: Optional[list[str]] = None,
        is_inferred: Optional[bool] = None,
        notes: Optional[str] = None,
    ) -> Provenance:
        """Construct a complete Provenance record with initial supporting evidence."""
        reliability = self.get_reliability(source_id, source_type)
        inferred = (
            is_inferred
            if is_inferred is not None
            else source_type == SourceType.AGENT_INFERENCE
        )
        verification = (
            VerificationStatus.VERIFIED
            if source_type in (SourceType.SYSTEM_AUDIT, SourceType.AUTHORITATIVE_DOC)
            and reliability >= 0.85
            else VerificationStatus.UNVERIFIED
        )
        initial_evidence = EvidenceItem(
            source_id=source_id,
            source_type=source_type,
            stance="supports",
            statement=original_statement,
            reliability=reliability,
            timestamp=source_timestamp or utc_now(),
            notes=notes,
        )
        return Provenance(
            original_statement=original_statement,
            source_type=source_type,
            source_id=source_id,
            source_timestamp=source_timestamp,
            recorded_timestamp=utc_now(),
            extraction_confidence=round(max(0.0, min(1.0, extraction_confidence)), 4),
            source_reliability=reliability,
            verification_status=verification,
            supporting_evidence=[initial_evidence],
            challenging_evidence=[],
            corroborated_by=[source_id],
            challenged_by=[],
            derived_from=derived_from or [],
            is_inferred=inferred,
            notes=notes,
        )

    def compute_confidence_dimensions(
        self,
        provenance: Provenance,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        temporal_certainty: float = 0.85,
        confidence_override: Optional[float] = None,
    ) -> ConfidenceDimensions:
        """Compute separate confidence dimensions and calibrated overall confidence."""
        ext_conf = provenance.extraction_confidence
        src_rel = provenance.source_reliability

        # Corroboration score based on distinct supporting sources beyond origin
        extra_supports = max(0, len(set(provenance.corroborated_by)) - 1)
        corrob_score = min(1.0, 0.25 * extra_supports)

        challenge_count = len(provenance.challenging_evidence)

        if confidence_override is not None:
            overall = round(max(0.01, min(0.99, confidence_override)), 4)
        else:
            overall = (
                0.55 * src_rel
                + 0.25 * ext_conf
                + 0.12 * temporal_certainty
                + 0.08 * min(1.0, 0.5 + corrob_score)
            )
            overall += 0.04 * min(extra_supports, 3)
            overall -= 0.14 * challenge_count

            if provenance.is_inferred:
                overall -= 0.05

            if status == MemoryStatus.REJECTED:
                overall = min(overall, 0.15)
            elif status == MemoryStatus.CONTESTED:
                overall = min(overall, 0.62)
            elif status == MemoryStatus.PENDING_REVIEW:
                overall = min(overall, 0.68)

            overall = round(max(0.05, min(0.99, overall)), 4)

        return ConfidenceDimensions(
            extraction_confidence=round(ext_conf, 4),
            source_reliability=round(src_rel, 4),
            corroboration_score=round(corrob_score, 4),
            temporal_certainty=round(temporal_certainty, 4),
            overall_confidence=overall,
        )

    def add_supporting_evidence(
        self,
        memory: MemoryNode,
        source_id: str,
        source_type: SourceType,
        statement: str,
        notes: Optional[str] = None,
    ) -> bool:
        """Add supporting evidence from another source and refresh confidence."""
        reliability = self.get_reliability(source_id, source_type)
        already_supported = source_id in memory.provenance.corroborated_by

        ev = EvidenceItem(
            source_id=source_id,
            source_type=source_type,
            stance="supports",
            statement=statement,
            reliability=reliability,
            notes=notes,
        )
        memory.provenance.supporting_evidence.append(ev)
        if not already_supported:
            memory.provenance.corroborated_by.append(source_id)

        # Promote to verified if corroborated by >=2 distinct reliable sources
        distinct_reliable = [
            e
            for e in memory.provenance.supporting_evidence
            if e.reliability >= 0.75
        ]
        if len({e.source_id for e in distinct_reliable}) >= 2 and memory.status == MemoryStatus.ACTIVE:
            memory.provenance.verification_status = VerificationStatus.VERIFIED

        dims = self.compute_confidence_dimensions(
            memory.provenance,
            status=memory.status,
            temporal_certainty=memory.confidence_dimensions.temporal_certainty,
        )
        memory.confidence_dimensions = dims
        memory.confidence = dims.overall_confidence

        self.record_event(
            action="CORROBORATE",
            memory_id=memory.id,
            source_id=source_id,
            detail=f"Added supporting evidence from {source_id}; confidence={memory.confidence:.2f}",
        )
        return not already_supported

    def add_challenging_evidence(
        self,
        memory: MemoryNode,
        source_id: str,
        source_type: SourceType,
        statement: str,
        notes: Optional[str] = None,
    ) -> None:
        """Attach challenging evidence to a memory and lower its confidence."""
        reliability = self.get_reliability(source_id, source_type)
        ev = EvidenceItem(
            source_id=source_id,
            source_type=source_type,
            stance="challenges",
            statement=statement,
            reliability=reliability,
            notes=notes,
        )
        memory.provenance.challenging_evidence.append(ev)
        if source_id not in memory.provenance.challenged_by:
            memory.provenance.challenged_by.append(source_id)
        if memory.status == MemoryStatus.CONTESTED:
            memory.provenance.verification_status = VerificationStatus.DISPUTED

        dims = self.compute_confidence_dimensions(
            memory.provenance,
            status=memory.status,
            temporal_certainty=memory.confidence_dimensions.temporal_certainty,
        )
        memory.confidence_dimensions = dims
        memory.confidence = dims.overall_confidence

        self.record_event(
            action="CHALLENGE",
            memory_id=memory.id,
            source_id=source_id,
            detail=f"Challenged by {source_id}; confidence={memory.confidence:.2f}",
        )

    def record_event(
        self, action: str, memory_id: str, source_id: str, detail: str
    ) -> None:
        self._audit_log.append(
            AuditEvent(
                timestamp=utc_now(),
                action=action,
                memory_id=memory_id,
                source_id=source_id,
                detail=detail,
            )
        )

    @property
    def audit_log(self) -> list[AuditEvent]:
        return list(self._audit_log)
