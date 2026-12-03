"""Core Memory Decision Engine for MemoryMesh.

Evaluates incoming information against existing memories using hybrid reasoning:
- Fact extraction & normalization
- Semantic similarity (FAISS / SentenceTransformers)
- Entity & attribute matching
- Context scope comparison
- Bitemporal overlap & chronological analysis
- Source reliability & confidence assessment
- Deterministic decision rules

Supported decisions: ADD, UPDATE, COEXIST, DUPLICATE, CONFLICT, REJECT, NEEDS_REVIEW.
"""

from __future__ import annotations

import re
import time
from typing import Optional

from memorymesh.config import MemoryMeshConfig
from memorymesh.contradiction import ClaimComparison, ContradictionEngine
from memorymesh.embeddings import VectorIndex
from memorymesh.extractor import FactExtractor, normalize_comparable_value
from memorymesh.models import (
    Claim,
    ConfidenceDimensions,
    ContextScope,
    ContradictionRecord,
    DecisionType,
    DependencyImpact,
    IngestionDecision,
    IngestionRequest,
    MemoryNode,
    MemoryStatus,
    ProposedChange,
    SourceType,
    TemporalRecord,
    TemporalStatus,
    VerificationStatus,
    new_id,
    utc_now,
)
from memorymesh.provenance import ProvenanceTracker
from memorymesh.temporal import (
    describe_temporal_overlap,
    ensure_utc,
)


class MemoryDecisionEngine:
    """Central intelligence engine that decides how incoming facts enter memory."""

    def __init__(
        self,
        config: MemoryMeshConfig,
        extractor: FactExtractor,
        vector_index: VectorIndex,
        provenance_tracker: ProvenanceTracker,
        contradiction_engine: Optional[ContradictionEngine] = None,
    ) -> None:
        self.config = config
        self.extractor = extractor
        self.vector_index = vector_index
        self.provenance = provenance_tracker
        self.contradiction = contradiction_engine or ContradictionEngine()

    def analyze(
        self,
        request: IngestionRequest,
        existing_memories: list[MemoryNode],
        dependency_preview_fn=None,
    ) -> IngestionDecision:
        """Analyze an incoming request and produce a complete, explainable decision."""
        t0 = time.perf_counter()
        raw_text = (request.content or "").strip()

        # 1. Basic syntactic validity check -> REJECT empty / gibberish inputs
        if self._is_invalid_statement(raw_text):
            claim = Claim(
                subject="invalid",
                attribute="statement",
                value=raw_text,
                extraction_confidence=0.1,
                extraction_method="validation_guard",
            )
            rel = self.provenance.get_reliability(request.source_id, request.source_type)
            dims = ConfidenceDimensions(
                extraction_confidence=0.1,
                source_reliability=rel,
                corroboration_score=0.0,
                temporal_certainty=0.0,
                overall_confidence=0.1,
            )
            return IngestionDecision(
                decision=DecisionType.REJECT,
                incoming_statement=raw_text,
                incoming_fact=claim,
                incoming_context=ContextScope(attributes=request.context, tags=request.tags),
                reasoning="Rejected invalid or non-substantive input statement.",
                supporting_evidence=["Input failed minimum semantic content validation."],
                confidence_dimensions=dims,
                proposed_changes=[
                    ProposedChange(
                        action="reject_incoming",
                        description="Reject invalid input without modifying memory store.",
                    )
                ],
                requires_human_review=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        # 2. Extract structured Claim & ContextScope
        if request.claim_override is not None:
            incoming_claim = request.claim_override
            incoming_context = ContextScope(attributes=request.context, tags=request.tags)
        else:
            incoming_claim, incoming_context = self.extractor.extract(
                raw_text,
                explicit_context=request.context,
                explicit_tags=request.tags,
            )

        # 3. Build Bitemporal record (NEVER invent valid_from/valid_to if omitted)
        temporal_certainty = 0.95 if request.valid_from is not None else 0.78
        if request.valid_from is not None and request.valid_to is not None:
            if ensure_utc(request.valid_to) <= ensure_utc(request.valid_from):
                rel = self.provenance.get_reliability(request.source_id, request.source_type)
                dims = ConfidenceDimensions(
                    extraction_confidence=incoming_claim.extraction_confidence,
                    source_reliability=rel,
                    corroboration_score=0.0,
                    temporal_certainty=0.05,
                    overall_confidence=0.1,
                )
                return IngestionDecision(
                    decision=DecisionType.REJECT,
                    incoming_statement=raw_text,
                    incoming_fact=incoming_claim,
                    incoming_context=incoming_context,
                    reasoning=(
                        "Rejected impossible temporal interval: valid_to is earlier than or equal to valid_from."
                    ),
                    supporting_evidence=[
                        f"valid_from={request.valid_from.isoformat()}, valid_to={request.valid_to.isoformat()}"
                    ],
                    confidence_dimensions=dims,
                    proposed_changes=[
                        ProposedChange(
                            action="reject_incoming",
                            description="Reject claim with inverted temporal bounds.",
                        )
                    ],
                    requires_human_review=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

        incoming_temporal = TemporalRecord(
            valid_from=ensure_utc(request.valid_from) if request.valid_from else None,
            valid_to=ensure_utc(request.valid_to) if request.valid_to else None,
            recorded_at=utc_now(),
            temporal_status=TemporalStatus.CURRENT,
            valid_time_explicit=request.valid_from is not None or request.valid_to is not None,
        )

        # 4. Build Provenance & initial ConfidenceDimensions
        incoming_prov = self.provenance.build_provenance(
            original_statement=raw_text,
            source_id=request.source_id,
            source_type=request.source_type,
            extraction_confidence=incoming_claim.extraction_confidence,
            source_timestamp=request.source_timestamp,
            is_inferred=request.is_inferred,
        )
        dims = self.provenance.compute_confidence_dimensions(
            incoming_prov,
            status=MemoryStatus.ACTIVE,
            temporal_certainty=temporal_certainty,
            confidence_override=request.confidence_override,
        )

        # 5. Candidate search (entity+attribute match + FAISS semantic search)
        non_rejected = [m for m in existing_memories if m.status != MemoryStatus.REJECTED]
        active_and_contested = [
            m
            for m in non_rejected
            if m.status in (MemoryStatus.ACTIVE, MemoryStatus.CONTESTED, MemoryStatus.PENDING_REVIEW)
        ]

        sim_map: dict[str, float] = {}
        query_text = f"{incoming_claim.subject} {incoming_claim.attribute} {incoming_claim.value} [{incoming_context.label()}] | {raw_text}"
        for mem_id, sim in self.vector_index.search(query_text, top_k=15):
            sim_map[mem_id] = sim

        comparisons: list[ClaimComparison] = []
        for mem in active_and_contested:
            sim = sim_map.get(mem.id, 0.0)
            cmp_res = self.contradiction.compare(
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                existing=mem,
                semantic_similarity=sim,
            )
            if cmp_res.relation != "unrelated" or sim >= self.config.similarity_candidate_threshold:
                comparisons.append(cmp_res)

        # Prioritize direct subject+attribute matches
        direct_matches = [c for c in comparisons if c.same_subject and c.same_attribute]

        # 6. Check semantic duplicate even if phrasing varied slightly
        if not direct_matches:
            for mem in active_and_contested:
                sim = sim_map.get(mem.id, 0.0)
                if (
                    sim >= self.config.similarity_duplicate_threshold
                    and incoming_context.relation_to(mem.context) == "identical"
                ):
                    return self._build_duplicate_decision(
                        request=request,
                        incoming_claim=incoming_claim,
                        incoming_context=incoming_context,
                        incoming_temporal=incoming_temporal,
                        incoming_prov=incoming_prov,
                        dims=dims,
                        target=mem,
                        reason_prefix=f"High semantic similarity ({sim:.2f} >= {self.config.similarity_duplicate_threshold:.2f}) in identical context.",
                        t0=t0,
                    )

        # 7. Evaluate direct matches (DUPLICATE -> UPDATE -> CONFLICT / REJECT / NEEDS_REVIEW -> COEXIST)
        dup_match = next((c for c in direct_matches if c.relation == "duplicate"), None)
        if dup_match is not None:
            return self._build_duplicate_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                target=dup_match.existing_memory,
                reason_prefix=dup_match.explanation,
                t0=t0,
            )

        update_candidates = [c for c in direct_matches if c.relation == "update_candidate"]
        conflict_candidates = [c for c in direct_matches if c.relation == "contradiction"]
        coexist_candidates = [
            c
            for c in direct_matches
            if c.relation in ("coexist_context", "coexist_multivalue", "coexist_historical")
        ]

        # Guard for out-of-order historical records arriving after a contested/undated entry:
        # If incoming has an explicit bounded past window proven earlier than an existing memory,
        # record it as historical COEXIST rather than a live contradiction against an undated node.
        hist_coexist = [c for c in coexist_candidates if c.relation == "coexist_historical"]
        if hist_coexist and incoming_temporal.valid_to is not None:
            return self._build_coexist_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                coexist_cmps=hist_coexist,
                t0=t0,
            )

        # 7a. Handle UPDATE candidates (explicit transition or newer chronological window)
        if update_candidates:
            target_cmp = self._select_primary_match(update_candidates)
            target = target_cmp.existing_memory

            # Guard: do NOT allow unreliable/rumor source to overwrite verified/high-trust memory
            if incoming_prov.source_reliability < self.config.reject_reliability_threshold and (
                target.provenance.source_reliability >= 0.70
            ):
                return self._build_reject_decision(
                    incoming_claim=incoming_claim,
                    incoming_context=incoming_context,
                    incoming_prov=incoming_prov,
                    dims=dims,
                    targets=[target],
                    reasoning=(
                        f"Rejected low-reliability claim (reliability={incoming_prov.source_reliability:.2f}, "
                        f"source_type={request.source_type.value}) attempting to overwrite trusted active memory "
                        f"[{target.id}] ('{target.content}', reliability={target.provenance.source_reliability:.2f})."
                    ),
                    t0=t0,
                )

            # Guard: ambiguous/uncertain transition -> NEEDS_REVIEW
            if self._is_uncertain_or_ambiguous(incoming_claim, dims):
                return self._build_review_decision(
                    request=request,
                    incoming_claim=incoming_claim,
                    incoming_context=incoming_context,
                    incoming_temporal=incoming_temporal,
                    incoming_prov=incoming_prov,
                    dims=dims,
                    targets=[target],
                    reasoning=(
                        f"Incoming update candidate carries uncertainty markers or low extraction confidence "
                        f"({incoming_claim.uncertainty_markers or 'low confidence'}) against active memory [{target.id}]. "
                        f"Flagged for human verification before superseding."
                    ),
                    review_reason="Uncertain update claim requires human verification before replacing active fact.",
                    t0=t0,
                )

            # Valid previous_value check if user explicitly mentioned "from X to Y"
            prev_note = ""
            if incoming_claim.previous_value:
                norm_prev = normalize_comparable_value(
                    incoming_claim.attribute, incoming_claim.previous_value
                )
                norm_ext = normalize_comparable_value(
                    target.claim.attribute, target.claim.value
                )
                if norm_prev == norm_ext:
                    prev_note = f" Explicit previous value '{incoming_claim.previous_value}' matches existing memory."
                else:
                    prev_note = (
                        f" Note: stated previous value '{incoming_claim.previous_value}' differs slightly from stored "
                        f"'{target.claim.value}'."
                    )

            return self._build_update_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                targets=[c.existing_memory for c in update_candidates],
                reasoning=(
                    f"{target_cmp.explanation}{prev_note} Preserving [{target.id}] as historical "
                    f"and promoting new fact as current truth."
                ),
                dependency_preview_fn=dependency_preview_fn,
                t0=t0,
            )

        # 7b. Handle CONFLICT candidates (overlapping context + valid time, incompatible values)
        if conflict_candidates:
            target_cmp = self._select_primary_match(conflict_candidates)
            target = target_cmp.existing_memory

            # If incoming source is demonstrably unreliable (e.g., rumor/unverified < 0.35) vs trusted memory
            if (
                incoming_prov.source_reliability < self.config.reject_reliability_threshold
                and target.provenance.source_reliability - incoming_prov.source_reliability >= 0.35
            ):
                return self._build_reject_decision(
                    incoming_claim=incoming_claim,
                    incoming_context=incoming_context,
                    incoming_prov=incoming_prov,
                    dims=dims,
                    targets=[target],
                    reasoning=(
                        f"Rejected unreliable claim from '{request.source_id}' "
                        f"(reliability={incoming_prov.source_reliability:.2f}) because it contradicts "
                        f"higher-reliability active memory [{target.id}] ('{target.content}', "
                        f"reliability={target.provenance.source_reliability:.2f}) without transition evidence."
                    ),
                    t0=t0,
                )

            # If incoming statement is hedged/uncertain/ambiguous -> NEEDS_REVIEW
            if self._is_uncertain_or_ambiguous(incoming_claim, dims):
                return self._build_review_decision(
                    request=request,
                    incoming_claim=incoming_claim,
                    incoming_context=incoming_context,
                    incoming_temporal=incoming_temporal,
                    incoming_prov=incoming_prov,
                    dims=dims,
                    targets=[target],
                    reasoning=(
                        f"Ambiguous or hedged claim ({', '.join(incoming_claim.uncertainty_markers) or 'low confidence'}) "
                        f"conflicts with active memory [{target.id}] ('{target.content}'). "
                        f"Requires human review."
                    ),
                    review_reason="Ambiguous claim conflicts with active memory; evidence insufficient.",
                    t0=t0,
                )

            # Otherwise -> genuine CONFLICT requiring conflict record & manual resolution
            return self._build_conflict_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                conflict_cmps=conflict_candidates,
                t0=t0,
            )

        # 8. Unreliable standalone claim (e.g., explicit rumor/unverified with reliability < 0.35)
        if incoming_prov.source_reliability < self.config.reject_reliability_threshold:
            return self._build_reject_decision(
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_prov=incoming_prov,
                dims=dims,
                targets=[],
                reasoning=(
                    f"Rejected unverified/unreliable claim from '{request.source_id}' "
                    f"(source_type={request.source_type.value}, reliability={incoming_prov.source_reliability:.2f} "
                    f"< threshold={self.config.reject_reliability_threshold:.2f})."
                ),
                t0=t0,
            )

        # 9. Ambiguous / hedged / low-confidence standalone claim -> NEEDS_REVIEW
        if self._is_uncertain_or_ambiguous(incoming_claim, dims):
            return self._build_review_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                targets=[c.existing_memory for c in coexist_candidates],
                reasoning=(
                    f"Flagged for human review due to insufficient certainty "
                    f"(markers={incoming_claim.uncertainty_markers}, "
                    f"extraction_confidence={incoming_claim.extraction_confidence:.2f}, "
                    f"overall_confidence={dims.overall_confidence:.2f})."
                ),
                review_reason="Insufficient confidence or explicit uncertainty markers detected.",
                t0=t0,
            )

        # 10. Contextual / Multi-valued / Historical COEXIST
        if coexist_candidates:
            return self._build_coexist_decision(
                request=request,
                incoming_claim=incoming_claim,
                incoming_context=incoming_context,
                incoming_temporal=incoming_temporal,
                incoming_prov=incoming_prov,
                dims=dims,
                coexist_cmps=coexist_candidates,
                t0=t0,
            )

        # 11. Genuinely new memory -> ADD
        return self._build_add_decision(
            request=request,
            incoming_claim=incoming_claim,
            incoming_context=incoming_context,
            incoming_temporal=incoming_temporal,
            incoming_prov=incoming_prov,
            dims=dims,
            t0=t0,
        )

    def _is_invalid_statement(self, text: str) -> bool:
        if len(text) < 4:
            return True
        alpha_tokens = re.findall(r"[a-zA-Z0-9]{2,}", text)
        if len(alpha_tokens) < 2:
            return True
        return False

    def _is_uncertain_or_ambiguous(
        self, claim: Claim, dims: ConfidenceDimensions
    ) -> bool:
        if len(claim.uncertainty_markers) > 0:
            return True
        if claim.extraction_confidence < self.config.review_confidence_threshold:
            return True
        if dims.overall_confidence < self.config.review_confidence_threshold:
            return True
        return False

    @staticmethod
    def _select_primary_match(comparisons: list[ClaimComparison]) -> ClaimComparison:
        return max(
            comparisons,
            key=lambda c: (
                c.existing_memory.provenance.source_reliability,
                c.existing_memory.confidence,
                c.semantic_similarity,
            ),
        )

    @staticmethod
    def _summarize_existing(memories: list[MemoryNode]) -> list[dict[str, object]]:
        return [
            {
                "id": m.id,
                "content": m.content,
                "subject": m.claim.subject,
                "attribute": m.claim.attribute,
                "value": m.claim.value,
                "context": m.context.attributes,
                "status": m.status.value,
                "source_id": m.provenance.source_id,
                "source_type": m.provenance.source_type.value,
                "confidence": m.confidence,
            }
            for m in memories
        ]

    def _make_memory_node(
        self,
        request: IngestionRequest,
        claim: Claim,
        context: ContextScope,
        temporal: TemporalRecord,
        provenance,
        dims: ConfidenceDimensions,
        status: MemoryStatus,
        version: int = 1,
    ) -> MemoryNode:
        return MemoryNode(
            id=new_id("mem"),
            content=request.content.strip(),
            claim=claim,
            context=context,
            temporal=temporal,
            provenance=provenance,
            confidence=dims.overall_confidence,
            confidence_dimensions=dims,
            status=status,
            depends_on_memory_ids=list(request.depends_on),
            metadata=dict(request.metadata),
            version=version,
        )

    def _build_add_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        t0: float,
    ) -> IngestionDecision:
        mem = self._make_memory_node(
            request,
            incoming_claim,
            incoming_context,
            incoming_temporal,
            incoming_prov,
            dims,
            status=MemoryStatus.ACTIVE,
        )
        return IngestionDecision(
            decision=DecisionType.ADD,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[],
            existing_memories_summary=[],
            reasoning=(
                f"No conflicting or duplicate active memory found for "
                f"({incoming_claim.subject}, {incoming_claim.attribute}) in context [{incoming_context.label()}]. "
                f"Storing as new active memory."
            ),
            supporting_evidence=[
                f"Source: {request.source_id} ({request.source_type.value}, reliability={incoming_prov.source_reliability:.2f})",
                f"Extraction method: {incoming_claim.extraction_method} (confidence={incoming_claim.extraction_confidence:.2f})",
            ],
            confidence_dimensions=dims,
            proposed_changes=[
                ProposedChange(
                    action="create_memory",
                    target_memory_id=mem.id,
                    description=f"Create active memory [{mem.id}] for '{mem.content}'.",
                )
            ],
            requires_human_review=False,
            memory=mem,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_duplicate_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        target: MemoryNode,
        reason_prefix: str,
        t0: float,
    ) -> IngestionDecision:
        distinct_source = request.source_id not in target.provenance.corroborated_by
        changes = []
        if distinct_source:
            changes.append(
                ProposedChange(
                    action="corroborate_memory",
                    target_memory_id=target.id,
                    description=(
                        f"Add corroborating evidence from '{request.source_id}' to existing memory [{target.id}]."
                    ),
                )
            )
        else:
            changes.append(
                ProposedChange(
                    action="reject_incoming",
                    target_memory_id=target.id,
                    description=f"Skip duplicate insertion; already stored in [{target.id}] from '{request.source_id}'.",
                )
            )

        return IngestionDecision(
            decision=DecisionType.DUPLICATE,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[target.id],
            existing_memories_summary=self._summarize_existing([target]),
            reasoning=(
                f"{reason_prefix} "
                + (
                    f"Corroborating existing memory [{target.id}] with new source '{request.source_id}'."
                    if distinct_source
                    else f"Same claim already recorded from '{request.source_id}'."
                )
            ),
            supporting_evidence=[
                f"Matched existing memory [{target.id}]: '{target.content}'",
                f"Existing corroborators: {target.provenance.corroborated_by}",
            ],
            confidence_dimensions=dims,
            proposed_changes=changes,
            requires_human_review=False,
            memory=target,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_coexist_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        coexist_cmps: list[ClaimComparison],
        t0: float,
    ) -> IngestionDecision:
        primary = coexist_cmps[0]
        is_hist = primary.relation == "coexist_historical"
        if is_hist:
            incoming_temporal.temporal_status = TemporalStatus.HISTORICAL
            mem_status = MemoryStatus.HISTORICAL
        else:
            mem_status = MemoryStatus.ACTIVE

        mem = self._make_memory_node(
            request,
            incoming_claim,
            incoming_context,
            incoming_temporal,
            incoming_prov,
            dims,
            status=mem_status,
        )
        targets = [c.existing_memory for c in coexist_cmps]
        changes = [
            ProposedChange(
                action="create_memory",
                target_memory_id=mem.id,
                description=f"Create coexisting ({mem_status.value}) memory [{mem.id}] for context [{incoming_context.label()}].",
            ),
            ProposedChange(
                action="create_edge",
                target_memory_id=targets[0].id,
                description=(
                    f"Link [{mem.id}] -> [{targets[0].id}] with "
                    + ("SUPERSEDED_BY (out-of-order historical)." if is_hist else "COEXISTS_WITH.")
                ),
            ),
        ]

        return IngestionDecision(
            decision=DecisionType.COEXIST,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[t.id for t in targets],
            existing_memories_summary=self._summarize_existing(targets),
            reasoning=" | ".join(c.explanation for c in coexist_cmps),
            supporting_evidence=[
                f"Incoming context: [{incoming_context.label()}]",
                f"Existing contexts: {[t.context.label() for t in targets]}",
            ],
            confidence_dimensions=dims,
            proposed_changes=changes,
            requires_human_review=False,
            memory=mem,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_update_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        targets: list[MemoryNode],
        reasoning: str,
        dependency_preview_fn,
        t0: float,
    ) -> IngestionDecision:
        max_ver = max(t.version for t in targets)
        mem = self._make_memory_node(
            request,
            incoming_claim,
            incoming_context,
            incoming_temporal,
            incoming_prov,
            dims,
            status=MemoryStatus.ACTIVE,
            version=max_ver + 1,
        )

        changes: list[ProposedChange] = [
            ProposedChange(
                action="create_memory",
                target_memory_id=mem.id,
                description=f"Create updated active memory v{mem.version} [{mem.id}]: '{mem.content}'.",
            )
        ]
        for t in targets:
            changes.append(
                ProposedChange(
                    action="supersede_memory",
                    target_memory_id=t.id,
                    description=(
                        f"Mark [{t.id}] ('{t.claim.value}') as HISTORICAL and set superseded_by=[{mem.id}]."
                    ),
                )
            )

        dep_impacts: list[DependencyImpact] = []
        if dependency_preview_fn is not None:
            dep_impacts = dependency_preview_fn(targets, mem)
            for imp in dep_impacts:
                changes.append(
                    ProposedChange(
                        action="flag_dependent_memory",
                        target_memory_id=imp.dependent_memory_id,
                        description=f"Flag dependent memory [{imp.dependent_memory_id}] for re-evaluation: {imp.explanation}",
                    )
                )

        return IngestionDecision(
            decision=DecisionType.UPDATE,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[t.id for t in targets],
            existing_memories_summary=self._summarize_existing(targets),
            reasoning=reasoning,
            supporting_evidence=[
                f"Transition detected={incoming_claim.is_transition}; new_value='{incoming_claim.value}'",
                *[f"Supersedes [{t.id}] ('{t.content}')" for t in targets],
            ],
            confidence_dimensions=dims,
            proposed_changes=changes,
            requires_human_review=len(dep_impacts) > 0,
            review_reason=(
                f"{len(dep_impacts)} dependent memory(ies) require re-evaluation after update."
                if dep_impacts
                else None
            ),
            memory=mem,
            dependency_impacts=dep_impacts,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_conflict_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        conflict_cmps: list[ClaimComparison],
        t0: float,
    ) -> IngestionDecision:
        incoming_prov.verification_status = VerificationStatus.DISPUTED
        contested_dims = self.provenance.compute_confidence_dimensions(
            incoming_prov,
            status=MemoryStatus.CONTESTED,
            temporal_certainty=dims.temporal_certainty,
            confidence_override=request.confidence_override,
        )
        mem = self._make_memory_node(
            request,
            incoming_claim,
            incoming_context,
            incoming_temporal,
            incoming_prov,
            contested_dims,
            status=MemoryStatus.CONTESTED,
        )

        contradictions: list[ContradictionRecord] = []
        changes: list[ProposedChange] = [
            ProposedChange(
                action="create_memory",
                target_memory_id=mem.id,
                description=f"Store incoming claim [{mem.id}] with CONTESTED status pending resolution.",
            )
        ]

        targets = [c.existing_memory for c in conflict_cmps]
        for cmp_res in conflict_cmps:
            ext = cmp_res.existing_memory
            severity = self.contradiction.assess_severity(
                incoming_prov.source_reliability, ext, incoming_context
            )
            conf_rec = ContradictionRecord(
                incoming_memory_id=mem.id,
                existing_memory_id=ext.id,
                conflict_type="value_contradiction" if cmp_res.same_polarity else "polarity_contradiction",
                severity=severity,
                status="unresolved",
                explanation=cmp_res.explanation,
                evidence_comparison={
                    "existing_source": ext.provenance.source_id,
                    "existing_source_type": ext.provenance.source_type.value,
                    "existing_reliability": ext.provenance.source_reliability,
                    "existing_value": ext.claim.value,
                    "incoming_source": request.source_id,
                    "incoming_source_type": request.source_type.value,
                    "incoming_reliability": incoming_prov.source_reliability,
                    "incoming_value": incoming_claim.value,
                },
                temporal_overlap=describe_temporal_overlap(incoming_temporal, ext.temporal),
                context_comparison=(
                    f"Relation={cmp_res.context_relation}; existing=[{ext.context.label()}], "
                    f"incoming=[{incoming_context.label()}]"
                ),
            )
            contradictions.append(conf_rec)
            changes.append(
                ProposedChange(
                    action="mark_contested",
                    target_memory_id=ext.id,
                    description=f"Mark [{ext.id}] as CONTESTED and attach challenging evidence.",
                )
            )
            changes.append(
                ProposedChange(
                    action="create_contradiction",
                    target_memory_id=conf_rec.id,
                    description=f"Create ContradictionRecord [{conf_rec.id}] (severity={severity}).",
                )
            )

        return IngestionDecision(
            decision=DecisionType.CONFLICT,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[t.id for t in targets],
            existing_memories_summary=self._summarize_existing(targets),
            reasoning=" | ".join(c.explanation for c in conflict_cmps),
            supporting_evidence=[
                f"Incoming: '{incoming_claim.value}' from {request.source_id} (rel={incoming_prov.source_reliability:.2f})",
                *[
                    f"Existing [{t.id}]: '{t.claim.value}' from {t.provenance.source_id} (rel={t.provenance.source_reliability:.2f})"
                    for t in targets
                ],
            ],
            confidence_dimensions=contested_dims,
            proposed_changes=changes,
            requires_human_review=True,
            review_reason="Unresolved contradiction between incompatible active claims.",
            memory=mem,
            contradictions=contradictions,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_reject_decision(
        self,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_prov,
        dims: ConfidenceDimensions,
        targets: list[MemoryNode],
        reasoning: str,
        t0: float,
    ) -> IngestionDecision:
        rejected_dims = self.provenance.compute_confidence_dimensions(
            incoming_prov,
            status=MemoryStatus.REJECTED,
            temporal_certainty=dims.temporal_certainty,
        )
        return IngestionDecision(
            decision=DecisionType.REJECT,
            incoming_statement=incoming_prov.original_statement,
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[t.id for t in targets],
            existing_memories_summary=self._summarize_existing(targets),
            reasoning=reasoning,
            supporting_evidence=[
                f"Source '{incoming_prov.source_id}' ({incoming_prov.source_type.value}) reliability={incoming_prov.source_reliability:.2f}",
                *[f"Protected memory [{t.id}] reliability={t.provenance.source_reliability:.2f}" for t in targets],
            ],
            confidence_dimensions=rejected_dims,
            proposed_changes=[
                ProposedChange(
                    action="reject_incoming",
                    description="Reject unreliable or unsupported incoming claim; keep existing memories unchanged.",
                )
            ],
            requires_human_review=False,
            memory=None,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _build_review_decision(
        self,
        request: IngestionRequest,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        incoming_prov,
        dims: ConfidenceDimensions,
        targets: list[MemoryNode],
        reasoning: str,
        review_reason: str,
        t0: float,
    ) -> IngestionDecision:
        incoming_prov.verification_status = VerificationStatus.PENDING_REVIEW
        review_dims = self.provenance.compute_confidence_dimensions(
            incoming_prov,
            status=MemoryStatus.PENDING_REVIEW,
            temporal_certainty=dims.temporal_certainty,
            confidence_override=request.confidence_override,
        )
        mem = self._make_memory_node(
            request,
            incoming_claim,
            incoming_context,
            incoming_temporal,
            incoming_prov,
            review_dims,
            status=MemoryStatus.PENDING_REVIEW,
        )
        return IngestionDecision(
            decision=DecisionType.NEEDS_REVIEW,
            incoming_statement=request.content.strip(),
            incoming_fact=incoming_claim,
            incoming_context=incoming_context,
            existing_memory_ids=[t.id for t in targets],
            existing_memories_summary=self._summarize_existing(targets),
            reasoning=reasoning,
            supporting_evidence=[
                f"Uncertainty markers: {incoming_claim.uncertainty_markers}",
                f"Extraction confidence: {incoming_claim.extraction_confidence:.2f}",
                f"Source reliability: {incoming_prov.source_reliability:.2f}",
            ],
            confidence_dimensions=review_dims,
            proposed_changes=[
                ProposedChange(
                    action="flag_review",
                    target_memory_id=mem.id,
                    description=f"Store [{mem.id}] in PENDING_REVIEW state until human verification.",
                )
            ],
            requires_human_review=True,
            review_reason=review_reason,
            memory=mem,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
