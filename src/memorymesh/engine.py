"""Main MemoryMesh orchestrator tying storage, decisioning, graph, dependency, and retrieval together."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from memorymesh.config import MemoryMeshConfig
from memorymesh.contradiction import ContradictionEngine
from memorymesh.database import MemoryDatabase
from memorymesh.decision_engine import MemoryDecisionEngine
from memorymesh.dependency import DependencyEngine
from memorymesh.embeddings import EmbeddingProvider, VectorIndex
from memorymesh.extractor import FactExtractor
from memorymesh.graph_engine import MemoryGraph
from memorymesh.logging_utils import get_logger
from memorymesh.models import (
    ContradictionRecord,
    DependencyImpact,
    DecisionType,
    GraphEdge,
    GraphEdgeType,
    IngestionDecision,
    IngestionRequest,
    MemoryNode,
    MemoryStatus,
    RetrievalQuery,
    RetrievalResult,
    SourceType,
    TemporalStatus,
    VerificationStatus,
    utc_now,
)
from memorymesh.provenance import ProvenanceTracker
from memorymesh.retrieval import ContextAwareRetriever
from memorymesh.temporal import build_timeline, clamp_superseded_window

logger = get_logger(__name__)


class MemoryMesh:
    """Conflict-Aware Long-Term AI Memory Platform."""

    def __init__(self, config: Optional[MemoryMeshConfig] = None) -> None:
        self.config = config or MemoryMeshConfig()
        self.db = MemoryDatabase(self.config.db_path)
        self.embedder = EmbeddingProvider(
            model_name=self.config.embedding_model,
            local_only=self.config.local_models_only,
        )
        self.vector_index = VectorIndex(self.embedder)
        self.extractor = FactExtractor(
            use_ollama=self.config.use_ollama,
            ollama_url=self.config.ollama_url,
            ollama_model=self.config.ollama_model,
            ollama_timeout=self.config.ollama_timeout,
        )
        self.provenance = ProvenanceTracker()
        self.contradiction_engine = ContradictionEngine()
        self.decision_engine = MemoryDecisionEngine(
            config=self.config,
            extractor=self.extractor,
            vector_index=self.vector_index,
            provenance_tracker=self.provenance,
            contradiction_engine=self.contradiction_engine,
        )
        self.graph = MemoryGraph()
        self.dependency_engine = DependencyEngine()
        self.retriever = ContextAwareRetriever(self.vector_index)
        self._sync_in_memory_indexes()

    def _sync_in_memory_indexes(self) -> None:
        """Rebuild FAISS index and NetworkX graph from SQLite source of truth."""
        memories = self.db.list_memories()
        edges = self.db.list_edges()
        contradictions = self.db.list_contradictions()
        non_rejected = [m for m in memories if m.status not in (MemoryStatus.REJECTED, MemoryStatus.DELETED)]
        self.vector_index.rebuild(non_rejected)
        self.graph.rebuild(memories, edges, contradictions)

    def close(self) -> None:
        self.db.close()

    def reset(self) -> None:
        """Reset all stored memories, decisions, conflicts, edges, and indexes."""
        self.db.reset()
        self._sync_in_memory_indexes()

    def preview_ingest(self, request: IngestionRequest) -> IngestionDecision:
        """Analyze an incoming memory WITHOUT mutating the database (Preview before Commit)."""
        existing = [m for m in self.db.list_memories() if m.status != MemoryStatus.DELETED]

        def _dep_preview(targets: list[MemoryNode], replacement: MemoryNode) -> list[DependencyImpact]:
            return self.dependency_engine.detect_impacts(
                superseded_memories=targets,
                replacement_memory=replacement,
                all_memories=existing,
                graph=self.graph,
            )

        return self.decision_engine.analyze(
            request=request,
            existing_memories=existing,
            dependency_preview_fn=_dep_preview,
        )

    def commit_decision(self, decision: IngestionDecision) -> IngestionDecision:
        """Persist a previewed IngestionDecision inside an atomic SQLite transaction."""
        if decision.committed:
            return decision

        now = utc_now()
        created_edges: list[GraphEdge] = []

        with self.db.transaction():
            # 1. Handle DUPLICATE corroboration
            if decision.decision == DecisionType.DUPLICATE:
                if decision.existing_memory_ids:
                    target = self.db.get_memory(decision.existing_memory_ids[0])
                    if target is not None:
                        src_id = (
                            decision.memory.provenance.source_id
                            if decision.memory is not None
                            else "corroborator"
                        )
                        # Check proposed changes for source_id if target was returned directly
                        if decision.memory is not None and src_id not in target.provenance.corroborated_by:
                            # Use the incoming statement's source info if available in supporting_evidence
                            pass
                        # Note: for DUPLICATE, decision.memory points to target; let's check proposed_changes
                        for ch in decision.proposed_changes:
                            if ch.action == "corroborate_memory":
                                # Extract source_id cleanly from description or supporting evidence
                                incoming_src = self._extract_corroborator_from_decision(decision)
                                if incoming_src and incoming_src not in target.provenance.corroborated_by:
                                    self.provenance.add_supporting_evidence(
                                        memory=target,
                                        source_id=incoming_src,
                                        source_type=SourceType.USER_EXPLICIT,
                                        statement=decision.incoming_statement,
                                        notes="Corroborated via duplicate ingestion.",
                                    )
                                    self.db.upsert_memory(target, commit=False)
                                    self.db.log_audit(
                                        "CORROBORATE",
                                        target.id,
                                        incoming_src,
                                        f"Corroborated duplicate claim; new confidence={target.confidence:.2f}",
                                        commit=False,
                                    )
                decision.committed = True
                self.db.save_decision(decision, commit=False)
                self._sync_in_memory_indexes()
                return decision

            # 2. Handle REJECT (record decision & audit only; never pollute active memory)
            if decision.decision == DecisionType.REJECT or decision.memory is None:
                self.db.log_audit(
                    "REJECT",
                    decision.existing_memory_ids[0] if decision.existing_memory_ids else "none",
                    "decision_engine",
                    decision.reasoning,
                    commit=False,
                )
                decision.committed = True
                self.db.save_decision(decision, commit=False)
                return decision

            new_mem = decision.memory
            self.db.upsert_memory(new_mem, commit=False)
            self.db.log_audit(
                decision.decision.value,
                new_mem.id,
                new_mem.provenance.source_id,
                f"Committed {decision.decision.value}: '{new_mem.content}'",
                commit=False,
            )

            # 3. Handle UPDATE: supersede existing memories & record dependency impacts
            if decision.decision == DecisionType.UPDATE:
                for old_id in decision.existing_memory_ids:
                    old_mem = self.db.get_memory(old_id)
                    if old_mem is None:
                        continue
                    clamp_superseded_window(
                        old_mem,
                        superseded_by_id=new_mem.id,
                        superseded_at=now,
                        incoming_valid_from=new_mem.temporal.valid_from,
                    )
                    self.db.upsert_memory(old_mem, commit=False)
                    edge = GraphEdge(
                        source_node_id=old_mem.id,
                        target_node_id=new_mem.id,
                        edge_type=GraphEdgeType.SUPERSEDED_BY,
                        reason=decision.reasoning,
                    )
                    created_edges.append(edge)
                    self.db.save_edge(edge, commit=False)

                for impact in decision.dependency_impacts:
                    self.db.upsert_dependency_impact(impact, commit=False)
                    dep_mem = self.db.get_memory(impact.dependent_memory_id)
                    if dep_mem is not None:
                        dep_mem.metadata["needs_reevaluation"] = True
                        dep_mem.metadata["reevaluation_reason"] = impact.explanation
                        self.db.upsert_memory(dep_mem, commit=False)
                    self.db.log_audit(
                        "DEPENDENCY_IMPACT",
                        impact.dependent_memory_id,
                        new_mem.provenance.source_id,
                        impact.explanation,
                        commit=False,
                    )

            # 4. Handle COEXIST: link COEXISTS_WITH or historical SUPERSEDED_BY
            elif decision.decision == DecisionType.COEXIST:
                for ext_id in decision.existing_memory_ids:
                    if new_mem.status == MemoryStatus.HISTORICAL:
                        edge = GraphEdge(
                            source_node_id=new_mem.id,
                            target_node_id=ext_id,
                            edge_type=GraphEdgeType.SUPERSEDED_BY,
                            reason="Out-of-order historical record precedes current active memory.",
                        )
                    else:
                        edge = GraphEdge(
                            source_node_id=new_mem.id,
                            target_node_id=ext_id,
                            edge_type=GraphEdgeType.COEXISTS_WITH,
                            reason=decision.reasoning,
                        )
                    created_edges.append(edge)
                    self.db.save_edge(edge, commit=False)

            # 5. Handle CONFLICT: mark existing contested, create contradiction records & edges
            elif decision.decision == DecisionType.CONFLICT:
                for ext_id in decision.existing_memory_ids:
                    ext_mem = self.db.get_memory(ext_id)
                    if ext_mem is not None:
                        ext_mem.status = MemoryStatus.CONTESTED
                        self.provenance.add_challenging_evidence(
                            memory=ext_mem,
                            source_id=new_mem.provenance.source_id,
                            source_type=new_mem.provenance.source_type,
                            statement=new_mem.content,
                            notes="Contradicting claim detected.",
                        )
                        self.db.upsert_memory(ext_mem, commit=False)
                        edge = GraphEdge(
                            source_node_id=new_mem.id,
                            target_node_id=ext_mem.id,
                            edge_type=GraphEdgeType.CONTRADICTS,
                            reason=decision.reasoning,
                        )
                        created_edges.append(edge)
                        self.db.save_edge(edge, commit=False)

                for conf in decision.contradictions:
                    self.db.upsert_contradiction(conf, commit=False)

            decision.created_edges = created_edges
            decision.committed = True
            self.db.save_decision(decision, commit=False)

        self._sync_in_memory_indexes()
        return decision

    @staticmethod
    def _extract_corroborator_from_decision(decision: IngestionDecision) -> Optional[str]:
        for ch in decision.proposed_changes:
            if ch.action == "corroborate_memory":
                import re

                m = re.search(r"from '([^']+)'", ch.description)
                if m:
                    return m.group(1)
        return None

    def ingest(self, request: IngestionRequest) -> IngestionDecision:
        """Analyze and immediately commit an ingestion request."""
        decision = self.preview_ingest(request)
        return self.commit_decision(decision)

    def resolve_conflict(
        self,
        contradiction_id: str,
        resolution: str,
        resolver_id: str = "human:reviewer",
        notes: str = "",
    ) -> ContradictionRecord:
        """Manually resolve an active conflict.

        `resolution` must be one of:
        - `accept_incoming`: Incoming becomes ACTIVE; existing becomes HISTORICAL (SUPERSEDED_BY).
        - `keep_existing`: Existing restored to ACTIVE; incoming becomes REJECTED.
        - `coexist`: Both become ACTIVE and linked with COEXISTS_WITH.
        """
        contradictions = {c.id: c for c in self.db.list_contradictions()}
        if contradiction_id not in contradictions:
            raise ValueError(f"Contradiction '{contradiction_id}' not found.")

        conf = contradictions[contradiction_id]
        incoming = self.db.get_memory(conf.incoming_memory_id)
        existing = self.db.get_memory(conf.existing_memory_id)
        if incoming is None or existing is None:
            raise ValueError("Referenced memories for contradiction could not be loaded.")

        now = utc_now()
        with self.db.transaction():
            if resolution == "accept_incoming":
                incoming.status = MemoryStatus.ACTIVE
                incoming.provenance.verification_status = VerificationStatus.VERIFIED
                incoming.confidence_dimensions = self.provenance.compute_confidence_dimensions(
                    incoming.provenance, status=MemoryStatus.ACTIVE
                )
                incoming.confidence = incoming.confidence_dimensions.overall_confidence
                clamp_superseded_window(
                    existing,
                    superseded_by_id=incoming.id,
                    superseded_at=now,
                    incoming_valid_from=incoming.temporal.valid_from,
                )
                conf.status = "resolved_accept_incoming"
                self.db.save_edge(
                    GraphEdge(
                        source_node_id=existing.id,
                        target_node_id=incoming.id,
                        edge_type=GraphEdgeType.SUPERSEDED_BY,
                        reason=f"Manual conflict resolution by {resolver_id}: {notes or 'accepted incoming'}",
                    ),
                    commit=False,
                )
            elif resolution == "keep_existing":
                existing.status = MemoryStatus.ACTIVE
                existing.provenance.verification_status = VerificationStatus.VERIFIED
                existing.confidence_dimensions = self.provenance.compute_confidence_dimensions(
                    existing.provenance, status=MemoryStatus.ACTIVE
                )
                existing.confidence = existing.confidence_dimensions.overall_confidence
                incoming.status = MemoryStatus.REJECTED
                incoming.provenance.verification_status = VerificationStatus.REJECTED
                incoming.temporal.temporal_status = TemporalStatus.EXPIRED
                incoming.confidence = 0.10
                conf.status = "resolved_keep_existing"
            elif resolution == "coexist":
                existing.status = MemoryStatus.ACTIVE
                incoming.status = MemoryStatus.ACTIVE
                existing.provenance.verification_status = VerificationStatus.VERIFIED
                incoming.provenance.verification_status = VerificationStatus.VERIFIED
                conf.status = "resolved_coexist"
                self.db.save_edge(
                    GraphEdge(
                        source_node_id=incoming.id,
                        target_node_id=existing.id,
                        edge_type=GraphEdgeType.COEXISTS_WITH,
                        reason=f"Manual conflict resolution by {resolver_id}: marked coexistent.",
                    ),
                    commit=False,
                )
            else:
                raise ValueError(
                    "resolution must be 'accept_incoming', 'keep_existing', or 'coexist'"
                )

            conf.resolved_at = now
            conf.resolution_notes = notes or f"Resolved as {resolution} by {resolver_id}"
            self.db.upsert_memory(incoming, commit=False)
            self.db.upsert_memory(existing, commit=False)
            self.db.upsert_contradiction(conf, commit=False)
            self.db.log_audit(
                "RESOLVE_CONFLICT",
                conf.id,
                resolver_id,
                f"Resolved conflict {conf.id} -> {resolution}. {conf.resolution_notes}",
                commit=False,
            )

        self._sync_in_memory_indexes()
        return conf

    def resolve_pending_review(
        self,
        memory_id: str,
        approve: bool,
        reviewer_id: str = "human:reviewer",
        notes: str = "",
    ) -> MemoryNode:
        """Approve or reject a memory flagged as NEEDS_REVIEW."""
        mem = self.db.get_memory(memory_id)
        if mem is None:
            raise ValueError(f"Memory '{memory_id}' not found.")

        with self.db.transaction():
            if approve:
                mem.status = MemoryStatus.ACTIVE
                mem.provenance.verification_status = VerificationStatus.VERIFIED
                mem.confidence_dimensions = self.provenance.compute_confidence_dimensions(
                    mem.provenance, status=MemoryStatus.ACTIVE
                )
                mem.confidence = mem.confidence_dimensions.overall_confidence
            else:
                mem.status = MemoryStatus.REJECTED
                mem.provenance.verification_status = VerificationStatus.REJECTED
                mem.confidence = 0.10
            if notes:
                mem.provenance.notes = notes
            self.db.upsert_memory(mem, commit=False)
            self.db.log_audit(
                "RESOLVE_REVIEW",
                mem.id,
                reviewer_id,
                f"{'Approved' if approve else 'Rejected'} pending memory [{mem.id}]. {notes}",
                commit=False,
            )
        self._sync_in_memory_indexes()
        return mem

    def resolve_dependency_impact(
        self,
        impact_id: str,
        status: str = "resolved",
        reviewer_id: str = "human:reviewer",
    ) -> DependencyImpact:
        """Mark a dependency re-evaluation alert as resolved or unaffected."""
        impacts = {i.id: i for i in self.db.list_dependency_impacts()}
        if impact_id not in impacts:
            raise ValueError(f"DependencyImpact '{impact_id}' not found.")
        impact = impacts[impact_id]
        impact.impact_status = "unaffected" if status == "unaffected" else "resolved"
        impact.resolved_at = utc_now()

        with self.db.transaction():
            self.db.upsert_dependency_impact(impact, commit=False)
            dep_mem = self.db.get_memory(impact.dependent_memory_id)
            if dep_mem is not None:
                dep_mem.metadata.pop("needs_reevaluation", None)
                self.db.upsert_memory(dep_mem, commit=False)
            self.db.log_audit(
                "RESOLVE_DEPENDENCY",
                impact.dependent_memory_id,
                reviewer_id,
                f"Dependency impact {impact_id} marked {impact.impact_status}.",
                commit=False,
            )
        return impact

    def corroborate_memory(
        self,
        memory_id: str,
        source_id: str,
        source_type: SourceType = SourceType.USER_EXPLICIT,
        statement: Optional[str] = None,
    ) -> MemoryNode:
        """Add corroborating evidence from a distinct source to an existing memory."""
        mem = self.db.get_memory(memory_id)
        if mem is None:
            raise ValueError(f"Memory '{memory_id}' not found.")
        self.provenance.add_supporting_evidence(
            memory=mem,
            source_id=source_id,
            source_type=source_type,
            statement=statement or mem.content,
        )
        self.db.upsert_memory(mem)
        self.db.log_audit(
            "CORROBORATE",
            mem.id,
            source_id,
            f"Corroborated memory [{mem.id}]; confidence={mem.confidence:.2f}",
        )
        self._sync_in_memory_indexes()
        return mem

    def delete_memory(self, memory_id: str, source_id: str = "user:dashboard") -> bool:
        """Soft-delete a memory, preserving its original record and audit trail."""
        deleted = self.db.soft_delete_memory(memory_id, source_id=source_id)
        if deleted is None:
            return False
        self._sync_in_memory_indexes()
        return True

    def query(
        self,
        query_text: str,
        context: Optional[dict[str, str]] = None,
        as_of: Optional[datetime] = None,
        include_historical: bool = False,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Execute context- and time-aware hybrid memory retrieval."""
        rq = RetrievalQuery(
            query=query_text,
            context=context or {},
            as_of=as_of,
            include_historical=include_historical,
            top_k=top_k,
        )
        return self.retriever.retrieve(
            query=rq,
            memories=[m for m in self.db.list_memories() if m.status != MemoryStatus.DELETED],
            contradictions=self.db.list_contradictions(),
            graph=self.graph,
        )

    def timeline(self, subject: Optional[str] = None) -> list[dict[str, Any]]:
        """Return chronological bitemporal timeline optionally filtered by entity subject."""
        memories = [m for m in self.db.list_memories() if m.status != MemoryStatus.DELETED]
        if subject:
            s_low = subject.strip().lower()
            memories = [m for m in memories if s_low in m.claim.subject.lower()]
        return build_timeline(memories)

    def stats(self) -> dict[str, Any]:
        """Compute live platform statistics from SQLite and NetworkX."""
        all_memories = self.db.list_memories()
        deleted_count = sum(1 for m in all_memories if m.status == MemoryStatus.DELETED)
        memories = [m for m in all_memories if m.status != MemoryStatus.DELETED]
        contradictions = self.db.list_contradictions()
        impacts = self.db.list_dependency_impacts()
        decisions = self.db.list_decisions(limit=500)

        active = [m for m in memories if m.status == MemoryStatus.ACTIVE]
        historical = [m for m in memories if m.status == MemoryStatus.HISTORICAL]
        contested = [m for m in memories if m.status == MemoryStatus.CONTESTED]
        pending_review = [m for m in memories if m.status == MemoryStatus.PENDING_REVIEW]
        rejected_memories = [m for m in memories if m.status == MemoryStatus.REJECTED]
        rejected_decisions = [d for d in decisions if d.decision == DecisionType.REJECT]
        unresolved_conflicts = [c for c in contradictions if c.status == "unresolved"]
        pending_dep_impacts = [i for i in impacts if i.impact_status == "needs_reevaluation"]

        source_stats: dict[str, dict[str, Any]] = {}
        for m in memories:
            st = m.provenance.source_type.value
            bucket = source_stats.setdefault(
                st, {"count": 0, "avg_reliability": 0.0, "avg_confidence": 0.0}
            )
            bucket["count"] += 1
            bucket["avg_reliability"] += m.provenance.source_reliability
            bucket["avg_confidence"] += m.confidence

        for st, bucket in source_stats.items():
            cnt = bucket["count"]
            bucket["avg_reliability"] = round(bucket["avg_reliability"] / cnt, 3)
            bucket["avg_confidence"] = round(bucket["avg_confidence"] / cnt, 3)

        return {
            "total_memories": len(memories),
            "deleted_memories": deleted_count,
            "active_memories": len(active),
            "historical_memories": len(historical),
            "contested_memories": len(contested),
            "pending_reviews": len(pending_review) + len(pending_dep_impacts),
            "rejected_count": len(rejected_memories) + len(rejected_decisions),
            "unresolved_conflicts": len(unresolved_conflicts),
            "total_conflicts": len(contradictions),
            "pending_dependency_impacts": len(pending_dep_impacts),
            "total_decisions": len(decisions),
            "source_reliability_stats": source_stats,
            "graph_summary": self.graph.summary(),
            "embedding_backend": self.embedder.peek_backend(),
            "ollama_connected": self.extractor.ollama_available(),
        }
