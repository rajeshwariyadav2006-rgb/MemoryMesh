"""Core domain models for MemoryMesh: Conflict-Aware Long-Term AI Memory."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a short readable unique identifier."""
    return f"{prefix}_{uuid4().hex[:10]}"


class DecisionType(str, Enum):
    """Seven core memory decisions supported by the Memory Decision Engine."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    COEXIST = "COEXIST"
    DUPLICATE = "DUPLICATE"
    CONFLICT = "CONFLICT"
    REJECT = "REJECT"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class MemoryStatus(str, Enum):
    """Lifecycle status of a memory node."""

    ACTIVE = "active"
    HISTORICAL = "historical"
    CONTESTED = "contested"
    PENDING_REVIEW = "pending_review"
    REJECTED = "rejected"
    DELETED = "deleted"


class TemporalStatus(str, Enum):
    """Evaluated temporal validity state at a query instant."""

    CURRENT = "current"
    HISTORICAL = "historical"
    EXPIRED = "expired"
    FUTURE = "future"
    UNCERTAIN = "uncertain"


class SourceType(str, Enum):
    """Origin category for provenance tracking and baseline reliability scoring."""

    SYSTEM_AUDIT = "system_audit"
    AUTHORITATIVE_DOC = "authoritative_doc"
    USER_EXPLICIT = "user_explicit"
    TOOL_OBSERVATION = "tool_observation"
    AGENT_INFERENCE = "agent_inference"
    RUMOR = "rumor"
    UNVERIFIED = "unverified"


class VerificationStatus(str, Enum):
    """Verification state of a stored memory."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    DISPUTED = "disputed"
    PENDING_REVIEW = "pending_review"
    REJECTED = "rejected"


class GraphNodeType(str, Enum):
    """Node types in the MemoryMesh Knowledge Graph."""

    ENTITY = "Entity"
    MEMORY = "Memory"
    SOURCE = "Source"
    EVENT = "Event"
    PROJECT = "Project"
    CONTEXT = "Context"


class GraphEdgeType(str, Enum):
    """Typed relationships in the MemoryMesh Knowledge Graph."""

    HAS_ATTRIBUTE = "HAS_ATTRIBUTE"
    SUPERSEDED_BY = "SUPERSEDED_BY"
    CONTRADICTS = "CONTRADICTS"
    SUPPORTED_BY = "SUPPORTED_BY"
    DERIVED_FROM = "DERIVED_FROM"
    DEPENDS_ON = "DEPENDS_ON"
    COEXISTS_WITH = "COEXISTS_WITH"
    BELONGS_TO = "BELONGS_TO"


class Cardinality(str, Enum):
    """Whether an attribute normally holds one active value per context or multiple."""

    SINGLE_VALUED = "single_valued"
    MULTI_VALUED = "multi_valued"


class DependencySpec(BaseModel):
    """Dependency relationship detected or declared for a claim."""

    target_entity: str
    target_attribute: Optional[str] = None
    expected_value: Optional[str] = None
    relationship: str = "depends_on"
    detail: Optional[str] = None


class Claim(BaseModel):
    """Structured semantic representation extracted from raw memory text."""

    subject: str
    attribute: str
    value: str
    raw_value: Optional[str] = None
    polarity: Literal["positive", "negative"] = "positive"
    cardinality: Cardinality = Cardinality.SINGLE_VALUED
    is_transition: bool = False
    previous_value: Optional[str] = None
    reason: Optional[str] = None
    event_name: Optional[str] = None
    uncertainty_markers: list[str] = Field(default_factory=list)
    dependencies: list[DependencySpec] = Field(default_factory=list)
    extraction_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    extraction_method: str = "deterministic_nlp"
    is_inferred: bool = False
    modifiers: dict[str, str] = Field(default_factory=dict)

    def normalized_key(self) -> tuple[str, str]:
        """Return canonical (subject, attribute) key."""
        return (self.subject.strip().lower(), self.attribute.strip().lower())


class ContextScope(BaseModel):
    """Context dimensions under which a memory applies (empty = global)."""

    attributes: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    def normalized_attributes(self) -> dict[str, str]:
        """Normalize context keys and values for deterministic matching."""
        aliases = {
            "env": "environment",
            "proj": "project",
            "org": "organization",
            "dept": "department",
            "app": "application",
            "loc": "location",
            "period": "time_period",
        }
        normalized: dict[str, str] = {}
        for k, v in self.attributes.items():
            if v is None or str(v).strip() == "":
                continue
            key = aliases.get(k.strip().lower(), k.strip().lower())
            val = str(v).strip().lower()
            normalized[key] = val
        return normalized

    def is_global(self) -> bool:
        return len(self.normalized_attributes()) == 0

    def label(self) -> str:
        attrs = self.normalized_attributes()
        if not attrs:
            return "global"
        return ", ".join(f"{k}={v}" for k, v in sorted(attrs.items()))

    def relation_to(
        self, other: ContextScope
    ) -> Literal["identical", "disjoint", "narrower", "broader", "overlapping"]:
        """Classify how this context scope relates to another context scope."""
        a = self.normalized_attributes()
        b = other.normalized_attributes()

        if a == b:
            return "identical"

        shared_keys = set(a.keys()) & set(b.keys())
        for key in shared_keys:
            if a[key] != b[key]:
                return "disjoint"

        if not a and b:
            return "broader"
        if a and not b:
            return "narrower"

        if set(a.keys()).issuperset(set(b.keys())):
            return "narrower"
        if set(b.keys()).issuperset(set(a.keys())):
            return "broader"
        return "overlapping"

    def match_score(self, query_context: ContextScope) -> float:
        """Score compatibility between a memory's context and a query context."""
        mem_attrs = self.normalized_attributes()
        q_attrs = query_context.normalized_attributes()

        if not q_attrs:
            return 1.0 if not mem_attrs else 0.85

        if not mem_attrs:
            return 0.65

        shared_keys = set(mem_attrs.keys()) & set(q_attrs.keys())
        for key in shared_keys:
            if mem_attrs[key] != q_attrs[key]:
                return 0.0

        if not shared_keys:
            return 0.35

        coverage = len(shared_keys) / max(len(q_attrs), 1)
        extra_keys = len(set(mem_attrs.keys()) - set(q_attrs.keys()))
        penalty = 0.08 * extra_keys
        return round(max(0.1, min(1.0, 0.72 + 0.28 * coverage - penalty)), 4)


class TemporalRecord(BaseModel):
    """Bitemporal validity and transaction timeline for a memory."""

    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    recorded_at: datetime = Field(default_factory=utc_now)
    superseded_at: Optional[datetime] = None
    superseded_by: Optional[str] = None
    temporal_status: TemporalStatus = TemporalStatus.CURRENT
    valid_time_explicit: bool = False


class EvidenceItem(BaseModel):
    """A single supporting or challenging evidence record for a memory."""

    id: str = Field(default_factory=lambda: new_id("ev"))
    source_id: str
    source_type: SourceType
    stance: Literal["supports", "challenges"] = "supports"
    statement: str
    reliability: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=utc_now)
    notes: Optional[str] = None


class ConfidenceDimensions(BaseModel):
    """Multi-dimensional confidence breakdown."""

    extraction_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source_reliability: float = Field(default=0.75, ge=0.0, le=1.0)
    corroboration_score: float = Field(default=0.0, ge=0.0, le=1.0)
    temporal_certainty: float = Field(default=0.80, ge=0.0, le=1.0)
    overall_confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class Provenance(BaseModel):
    """Complete origin, trust, verification, and corroboration lineage for a memory."""

    original_statement: str
    source_type: SourceType = SourceType.USER_EXPLICIT
    source_id: str
    source_timestamp: Optional[datetime] = None
    recorded_timestamp: datetime = Field(default_factory=utc_now)
    extraction_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source_reliability: float = Field(default=0.82, ge=0.0, le=1.0)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    challenging_evidence: list[EvidenceItem] = Field(default_factory=list)
    corroborated_by: list[str] = Field(default_factory=list)
    challenged_by: list[str] = Field(default_factory=list)
    derived_from: list[str] = Field(default_factory=list)
    is_inferred: bool = False
    notes: Optional[str] = None


class MemoryNode(BaseModel):
    """A versioned, bitemporal, provenance-backed memory node."""

    id: str = Field(default_factory=lambda: new_id("mem"))
    content: str
    claim: Claim
    context: ContextScope = Field(default_factory=ContextScope)
    temporal: TemporalRecord = Field(default_factory=TemporalRecord)
    provenance: Provenance
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    confidence_dimensions: ConfidenceDimensions = Field(default_factory=ConfidenceDimensions)
    status: MemoryStatus = MemoryStatus.ACTIVE
    depends_on_memory_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 1


class GraphEdge(BaseModel):
    """A typed relationship in the MemoryMesh Knowledge Graph."""

    id: str = Field(default_factory=lambda: new_id("edge"))
    source_node_id: str
    target_node_id: str
    edge_type: GraphEdgeType
    reason: str
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContradictionRecord(BaseModel):
    """Audit record of a detected conflict between claims."""

    id: str = Field(default_factory=lambda: new_id("conf"))
    incoming_memory_id: str
    existing_memory_id: str
    conflict_type: str
    severity: Literal["low", "medium", "high", "critical"] = "high"
    status: Literal["unresolved", "resolved_accept_incoming", "resolved_keep_existing", "resolved_coexist"] = "unresolved"
    explanation: str
    evidence_comparison: dict[str, Any] = Field(default_factory=dict)
    temporal_overlap: str = ""
    context_comparison: str = ""
    resolution_notes: Optional[str] = None
    detected_at: datetime = Field(default_factory=utc_now)
    resolved_at: Optional[datetime] = None


class DependencyImpact(BaseModel):
    """Alert generated when an upstream memory change affects a dependent memory."""

    id: str = Field(default_factory=lambda: new_id("dep"))
    source_memory_id: str
    dependent_memory_id: str
    dependent_content: str
    relationship: str
    impact_status: Literal["needs_reevaluation", "resolved", "unaffected"] = "needs_reevaluation"
    explanation: str
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: Optional[datetime] = None


class ProposedChange(BaseModel):
    """Previewable mutation proposed by the Memory Decision Engine before committing."""

    action: Literal[
        "create_memory",
        "supersede_memory",
        "corroborate_memory",
        "mark_contested",
        "flag_review",
        "reject_incoming",
        "flag_dependent_memory",
        "create_contradiction",
        "create_edge",
    ]
    target_memory_id: Optional[str] = None
    description: str
    details: dict[str, Any] = Field(default_factory=dict)


class IngestionRequest(BaseModel):
    """Input payload for analyzing or ingesting a new memory."""

    content: str
    source_id: str = "user:default"
    source_type: SourceType = SourceType.USER_EXPLICIT
    context: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    source_timestamp: Optional[datetime] = None
    confidence_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    depends_on: list[str] = Field(default_factory=list)
    is_inferred: Optional[bool] = None
    claim_override: Optional[Claim] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionDecision(BaseModel):
    """Complete, explainable decision report for an incoming memory."""

    decision_id: str = Field(default_factory=lambda: new_id("dec"))
    decision: DecisionType
    incoming_statement: str
    incoming_fact: Claim
    incoming_context: ContextScope = Field(default_factory=ContextScope)
    existing_memory_ids: list[str] = Field(default_factory=list)
    existing_memories_summary: list[dict[str, Any]] = Field(default_factory=list)
    reasoning: str
    supporting_evidence: list[str] = Field(default_factory=list)
    confidence_dimensions: ConfidenceDimensions
    proposed_changes: list[ProposedChange] = Field(default_factory=list)
    requires_human_review: bool = False
    review_reason: Optional[str] = None
    memory: Optional[MemoryNode] = None
    contradictions: list[ContradictionRecord] = Field(default_factory=list)
    created_edges: list[GraphEdge] = Field(default_factory=list)
    dependency_impacts: list[DependencyImpact] = Field(default_factory=list)
    latency_ms: float = 0.0
    committed: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class RetrievalQuery(BaseModel):
    """Parameters for context- and time-aware hybrid memory retrieval."""

    query: str
    context: dict[str, str] = Field(default_factory=dict)
    as_of: Optional[datetime] = None
    include_historical: bool = False
    include_rejected: bool = False
    include_contested: bool = True
    include_pending_review: bool = True
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=50)


class RetrievalHit(BaseModel):
    """Ranked memory hit with full provenance, temporal, and dependency context."""

    memory: MemoryNode
    score: float
    semantic_similarity: float
    entity_match: float
    attribute_match: float
    temporal_status: TemporalStatus
    context_match: float
    active_conflicts: list[ContradictionRecord] = Field(default_factory=list)
    superseded_by: Optional[str] = None
    dependencies: list[str] = Field(default_factory=list)
    dependents: list[str] = Field(default_factory=list)
    explanation: str


class RetrievalResult(BaseModel):
    """Evidence-backed answer and ranked memories returned by retrieval."""

    query: RetrievalQuery
    as_of: datetime
    answer: str
    uncertainty_note: Optional[str] = None
    hits: list[RetrievalHit] = Field(default_factory=list)
    historical_notes: list[str] = Field(default_factory=list)
    conflict_warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
