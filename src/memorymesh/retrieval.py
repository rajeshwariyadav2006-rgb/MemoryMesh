"""Context- and time-aware hybrid memory retrieval and evidence-backed QA for MemoryMesh."""

from __future__ import annotations

import re
import time
from typing import Optional

from memorymesh.contradiction import ContradictionEngine
from memorymesh.embeddings import VectorIndex
from memorymesh.extractor import CONTEXT_ENV_MAP, normalize_token
from memorymesh.graph_engine import MemoryGraph
from memorymesh.models import (
    ContradictionRecord,
    ContextScope,
    MemoryNode,
    MemoryStatus,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    TemporalStatus,
)
from memorymesh.temporal import ensure_utc, evaluate_temporal_status


class ContextAwareRetriever:
    """Hybrid retriever combining vector similarity, entity/attribute, temporal, context, and provenance."""

    STOPWORDS = {
        "what", "which", "who", "why", "when", "where", "how", "does", "do", "did",
        "is", "are", "was", "were", "the", "a", "an", "in", "on", "for", "of",
        "to", "by", "it", "its", "currently", "previously", "latest", "used", "use",
        "uses", "version", "memories", "memory", "information", "about", "depend",
        "depends", "dependent", "contradictory", "uncertain", "changed",
    }

    def __init__(self, vector_index: VectorIndex) -> None:
        self.vector_index = vector_index

    def retrieve(
        self,
        query: RetrievalQuery,
        memories: list[MemoryNode],
        contradictions: list[ContradictionRecord],
        graph: MemoryGraph,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        as_of = ensure_utc(query.as_of) if query.as_of else ensure_utc(
            __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
        )
        intent = self._parse_query_intent(query)

        # Merge explicit context with any context inferred from the natural-language query
        merged_ctx_attrs = dict(query.context)
        for k, v in intent["inferred_context"].items():
            if k not in merged_ctx_attrs:
                merged_ctx_attrs[k] = v
        query_ctx = ContextScope(attributes=merged_ctx_attrs)

        # Index semantic similarities via FAISS
        sem_scores: dict[str, float] = {
            mid: sim for mid, sim in self.vector_index.search(query.query, top_k=max(30, query.top_k * 4))
        }

        # Map unresolved contradictions per memory
        conflicts_by_mem: dict[str, list[ContradictionRecord]] = {}
        for c in contradictions:
            if c.status == "unresolved":
                conflicts_by_mem.setdefault(c.incoming_memory_id, []).append(c)
                conflicts_by_mem.setdefault(c.existing_memory_id, []).append(c)

        # Special query intents: contradictory / uncertain / dependencies
        include_hist = query.include_historical or intent["wants_historical"]

        hits: list[RetrievalHit] = []
        historical_notes: list[str] = []
        conflict_warnings: list[str] = []

        query_tokens = self._meaningful_tokens(query.query)

        for mem in memories:
            if mem.status == MemoryStatus.REJECTED and not query.include_rejected:
                continue
            if mem.status == MemoryStatus.CONTESTED and not query.include_contested:
                continue
            if mem.status == MemoryStatus.PENDING_REVIEW and not query.include_pending_review:
                continue
            if mem.confidence < query.min_confidence:
                continue

            t_status = evaluate_temporal_status(mem, as_of=query.as_of)

            # Never return memories from the future relative to `as_of`
            if t_status == TemporalStatus.FUTURE:
                continue

            # Never return historical/expired memories as current truth unless historical requested!
            if not include_hist and t_status != TemporalStatus.CURRENT:
                if t_status == TemporalStatus.HISTORICAL:
                    historical_notes.append(
                        f"Excluded historical memory [{mem.id}] ('{mem.content}') superseded by [{mem.temporal.superseded_by}]."
                    )
                continue

            # If specifically asking "previously used", prioritize historical memories
            if intent["wants_previous_only"] and t_status != TemporalStatus.HISTORICAL:
                continue

            # Context filtering: exclude explicitly disjoint context if query specifies context
            ctx_score = mem.context.match_score(query_ctx)
            if query_ctx.normalized_attributes() and ctx_score == 0.0:
                continue

            sem_sim = sem_scores.get(mem.id, 0.0)
            ent_match = self._entity_match_score(query.query, query_tokens, mem)
            attr_match = self._attribute_match_score(query.query, query_tokens, mem)
            lexical = self._lexical_overlap(query_tokens, mem)

            # Special intent boosts
            intent_boost = 0.0
            mem_conflicts = conflicts_by_mem.get(mem.id, [])
            if intent["wants_contradictions"]:
                if mem.status == MemoryStatus.CONTESTED or mem_conflicts:
                    intent_boost += 0.45
                else:
                    continue
            if intent["wants_uncertain"]:
                if (
                    mem.status in (MemoryStatus.PENDING_REVIEW, MemoryStatus.CONTESTED)
                    or mem.confidence < 0.65
                    or bool(mem.claim.uncertainty_markers)
                    or mem.provenance.is_inferred
                ):
                    intent_boost += 0.40
                else:
                    continue
            if intent["wants_dependencies"]:
                deps = graph.get_dependencies(mem.id)
                dep_targets = [normalize_token(d.target_entity) for d in mem.claim.dependencies]
                q_low = query.query.lower()
                if (
                    mem.claim.attribute == "dependency"
                    or deps
                    or any(t in q_low for t in dep_targets)
                    or any(tok in mem.content.lower() for tok in query_tokens)
                ):
                    if mem.claim.attribute == "dependency" or deps:
                        intent_boost += 0.35
                else:
                    continue

            # Status / verification adjustment for factual queries
            status_adj = 0.0
            if not (intent["wants_contradictions"] or intent["wants_uncertain"]):
                if mem.status == MemoryStatus.ACTIVE:
                    status_adj += 0.08
                    if mem.provenance.verification_status.value == "verified":
                        status_adj += 0.04
                elif mem.status in (MemoryStatus.CONTESTED, MemoryStatus.PENDING_REVIEW):
                    status_adj -= 0.08

            # Weighted hybrid score
            score = (
                0.34 * sem_sim
                + 0.24 * ent_match
                + 0.14 * attr_match
                + 0.14 * ctx_score
                + 0.08 * lexical
                + 0.06 * mem.confidence
                + intent_boost
                + status_adj
            )

            # Require minimum relevance unless it's a special structural filter (contradictions/uncertain)
            if not (intent["wants_contradictions"] or intent["wants_uncertain"]):
                if max(sem_sim, ent_match, lexical) < 0.18 and intent_boost == 0.0:
                    continue

            if mem_conflicts:
                conflict_warnings.append(
                    f"Memory [{mem.id}] ('{mem.content}') has {len(mem_conflicts)} unresolved conflict(s)."
                )

            explanation = (
                f"score={score:.2f} (semantic={sem_sim:.2f}, entity={ent_match:.2f}, "
                f"attr={attr_match:.2f}, context={ctx_score:.2f}, conf={mem.confidence:.2f}, "
                f"temporal={t_status.value}, source={mem.provenance.source_id})"
            )
            hits.append(
                RetrievalHit(
                    memory=mem,
                    score=round(score, 4),
                    semantic_similarity=round(sem_sim, 4),
                    entity_match=round(ent_match, 4),
                    attribute_match=round(attr_match, 4),
                    temporal_status=t_status,
                    context_match=round(ctx_score, 4),
                    active_conflicts=mem_conflicts,
                    superseded_by=mem.temporal.superseded_by,
                    dependencies=graph.get_dependencies(mem.id),
                    dependents=graph.get_dependents(mem.id),
                    explanation=explanation,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        top_hits = hits[: query.top_k]

        answer, uncertainty_note = self._synthesize_answer(
            query=query,
            intent=intent,
            hits=top_hits,
            historical_notes=historical_notes,
            conflict_warnings=conflict_warnings,
        )

        return RetrievalResult(
            query=query,
            as_of=as_of,
            answer=answer,
            uncertainty_note=uncertainty_note,
            hits=top_hits,
            historical_notes=historical_notes[:10],
            conflict_warnings=sorted(set(conflict_warnings)),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _parse_query_intent(self, query: RetrievalQuery) -> dict:
        q = query.query.lower()
        inferred_ctx: dict[str, str] = {}

        for token, canonical_env in CONTEXT_ENV_MAP.items():
            if re.search(rf"\b(?:in|for|on)\s+{re.escape(token)}\b", q):
                inferred_ctx["environment"] = canonical_env
                break

        proj_m = re.search(r"\b(project\s+[a-z0-9_-]+)\b", q)
        if proj_m:
            inferred_ctx["project"] = proj_m.group(1).lower()

        wants_previous_only = any(
            w in q for w in ("previously", "used to", "former", "before migrating", "prior version", "old version")
        )
        wants_why = any(w in q for w in ("why ", "reason", "cause"))
        wants_who = any(w in q for w in ("who ", "which source", "provided the latest", "reported by"))
        wants_contradictions = any(
            w in q for w in ("contradict", "conflict", "disputed", "inconsistent")
        )
        wants_uncertain = any(
            w in q for w in ("uncertain", "unverified", "ambiguous", "pending review", "low confidence")
        )
        wants_dependencies = any(
            w in q for w in ("depend on", "depends on", "dependencies", "affected by", "impacted by")
        )
        wants_historical = wants_previous_only or wants_why or any(
            w in q for w in ("history", "timeline", "evolution", "earlier", "past")
        )

        return {
            "inferred_context": inferred_ctx,
            "wants_previous_only": wants_previous_only,
            "wants_historical": wants_historical,
            "wants_why": wants_why,
            "wants_who": wants_who,
            "wants_contradictions": wants_contradictions,
            "wants_uncertain": wants_uncertain,
            "wants_dependencies": wants_dependencies,
        }

    def _meaningful_tokens(self, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9_.-]+", text.lower()))
        return {t for t in tokens if len(t) >= 2 and t not in self.STOPWORDS}

    @staticmethod
    def _entity_match_score(query_text: str, query_tokens: set[str], mem: MemoryNode) -> float:
        subj_low = mem.claim.subject.lower()
        if subj_low and subj_low in query_text.lower():
            return 1.0
        subj_tokens = set(re.findall(r"[a-z0-9_.-]+", subj_low))
        if not subj_tokens:
            return 0.0
        overlap = len(subj_tokens & query_tokens)
        return round(overlap / len(subj_tokens), 4)

    @staticmethod
    def _attribute_match_score(query_text: str, query_tokens: set[str], mem: MemoryNode) -> float:
        q_low = query_text.lower()
        attr = mem.claim.attribute.lower()
        if attr.replace("_", " ") in q_low:
            return 1.0
        # Synonym checks for common questions
        if attr == "python_version" and "python" in q_low:
            return 0.95
        if attr == "database" and any(w in q_low for w in ("database", "db", "postgres", "mongo")):
            return 0.90
        if attr == "dependency" and "depend" in q_low:
            return 0.95
        attr_tokens = set(attr.split("_"))
        if attr_tokens & query_tokens:
            return 0.75
        return 0.0

    @staticmethod
    def _lexical_overlap(query_tokens: set[str], mem: MemoryNode) -> float:
        if not query_tokens:
            return 0.0
        mem_tokens = set(
            re.findall(
                r"[a-z0-9_.-]+",
                f"{mem.content} {mem.claim.subject} {mem.claim.value}".lower(),
            )
        )
        return round(len(query_tokens & mem_tokens) / max(len(query_tokens), 1), 4)

    def _synthesize_answer(
        self,
        query: RetrievalQuery,
        intent: dict,
        hits: list[RetrievalHit],
        historical_notes: list[str],
        conflict_warnings: list[str],
    ) -> tuple[str, Optional[str]]:
        if not hits:
            return (
                "Insufficient evidence available in MemoryMesh to answer this query reliably.",
                "No matching active or historical memories satisfied the query filters.",
            )

        top = hits[0]
        mem = top.memory
        uncertainty_note: Optional[str] = None

        if top.active_conflicts:
            uncertainty_note = (
                f"Contested information: {len(top.active_conflicts)} unresolved conflict(s) involve this claim."
            )
        elif mem.status == MemoryStatus.PENDING_REVIEW or mem.confidence < 0.60:
            uncertainty_note = (
                f"Low/pending confidence ({mem.confidence:.2f}, status={mem.status.value}); human verification recommended."
            )

        if intent["wants_contradictions"]:
            lines = [f"Found {len(hits)} contradictory/contested memory record(s):"]
            for h in hits:
                lines.append(
                    f"- [{h.memory.id}] {h.memory.content} (source={h.memory.provenance.source_id}, conf={h.memory.confidence:.2f})"
                )
            return "\n".join(lines), "Manual conflict resolution is required for contested claims."

        if intent["wants_uncertain"]:
            lines = [f"Found {len(hits)} uncertain or pending-review memory record(s):"]
            for h in hits:
                lines.append(
                    f"- [{h.memory.id}] {h.memory.content} (status={h.memory.status.value}, conf={h.memory.confidence:.2f})"
                )
            return "\n".join(lines), "These claims require verification or additional corroboration."

        if intent["wants_dependencies"]:
            lines = [f"Found {len(hits)} dependent memory record(s):"]
            for h in hits:
                lines.append(f"- [{h.memory.id}] {h.memory.content} (status={h.memory.status.value})")
            return "\n".join(lines), uncertainty_note

        if intent["wants_why"]:
            reasons = [
                f"- [{h.memory.id}] '{h.memory.content}' — Reason: {h.memory.claim.reason}"
                for h in hits
                if h.memory.claim.reason
            ]
            if reasons:
                return "Recorded rationale:\n" + "\n".join(reasons), uncertainty_note
            return (
                f"Latest matching record is '{mem.content}' (source={mem.provenance.source_id}), "
                "but no explicit reason clause was recorded.",
                "No explicit causal explanation was provided in the original statement.",
            )

        if intent["wants_who"]:
            return (
                f"Latest information ('{mem.content}') was provided by `{mem.provenance.source_id}` "
                f"({mem.provenance.source_type.value}, reliability={mem.provenance.source_reliability:.2f}) "
                f"and recorded at {mem.temporal.recorded_at.isoformat()}.",
                uncertainty_note,
            )

        if intent["wants_previous_only"]:
            return (
                f"Previously: {mem.content} (status={mem.status.value}, "
                f"superseded_by={mem.temporal.superseded_by}, source={mem.provenance.source_id}).",
                uncertainty_note,
            )

        # Default current-state / context-aware answer
        ctx_desc = f" in [{mem.context.label()}]" if not mem.context.is_global() else ""
        answer = (
            f"{mem.content}{ctx_desc} "
            f"[source: {mem.provenance.source_id}, confidence: {mem.confidence:.2f}, status: {mem.status.value}]"
        )
        return answer, uncertainty_note
