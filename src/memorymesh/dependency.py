"""Dependency intelligence engine for MemoryMesh.

Detects downstream dependent memories when foundational technologies, owners,
or entity attributes change, and flags affected records for human review without
silently overwriting dependent facts.
"""

from __future__ import annotations

import re
from typing import Iterable

from memorymesh.extractor import normalize_comparable_value, normalize_token
from memorymesh.graph_engine import MemoryGraph
from memorymesh.models import DependencyImpact, MemoryNode, MemoryStatus


class DependencyEngine:
    """Identifies dependent memories and evaluates cascade impact on updates."""

    def detect_impacts(
        self,
        superseded_memories: Iterable[MemoryNode],
        replacement_memory: MemoryNode,
        all_memories: list[MemoryNode],
        graph: MemoryGraph,
    ) -> list[DependencyImpact]:
        """Find all active memories that may be invalidated by replacing `superseded_memories`."""
        impacts: list[DependencyImpact] = []
        seen_dep_ids: set[str] = set()

        superseded_list = list(superseded_memories)
        superseded_ids = {m.id for m in superseded_list}

        for old_mem in superseded_list:
            old_val_norm = normalize_comparable_value(old_mem.claim.attribute, old_mem.claim.value)
            new_val_norm = normalize_comparable_value(
                replacement_memory.claim.attribute, replacement_memory.claim.value
            )
            if old_val_norm == new_val_norm:
                continue

            # 1. Explicit graph dependents
            graph_dep_ids = set(graph.get_dependents(old_mem.id))

            for cand in all_memories:
                if cand.id in superseded_ids or cand.id == replacement_memory.id:
                    continue
                if cand.status in (MemoryStatus.HISTORICAL, MemoryStatus.REJECTED):
                    continue
                if cand.id in seen_dep_ids:
                    continue

                reason = self._match_dependency_reason(
                    cand, old_mem, replacement_memory, is_graph_linked=(cand.id in graph_dep_ids)
                )
                if reason is not None:
                    seen_dep_ids.add(cand.id)
                    impacts.append(
                        DependencyImpact(
                            source_memory_id=replacement_memory.id,
                            dependent_memory_id=cand.id,
                            dependent_content=cand.content,
                            relationship="DEPENDS_ON",
                            impact_status="needs_reevaluation",
                            explanation=reason,
                        )
                    )

        return impacts

    def _match_dependency_reason(
        self,
        candidate: MemoryNode,
        old_mem: MemoryNode,
        new_mem: MemoryNode,
        is_graph_linked: bool,
    ) -> str | None:
        old_val = old_mem.claim.value
        old_val_norm = normalize_token(old_val)
        new_val = new_mem.claim.value

        # Check explicit depends_on_memory_ids
        if old_mem.id in candidate.depends_on_memory_ids or is_graph_linked:
            return (
                f"'{candidate.content}' explicitly depends on '{old_mem.claim.subject}' "
                f"({old_mem.claim.attribute}: '{old_val}' -> '{new_val}'). Re-evaluation required."
            )

        # Check claim.dependencies referencing the superseded value (e.g., "depends on PostgreSQL")
        for dep in candidate.claim.dependencies:
            if normalize_token(dep.target_entity) == old_val_norm:
                # If both share context or project, or candidate has no conflicting project context
                ctx_rel = candidate.context.relation_to(old_mem.context)
                if ctx_rel != "disjoint":
                    return (
                        f"'{candidate.claim.subject}' depends on '{dep.target_entity}', "
                        f"which '{old_mem.claim.subject}' changed from '{old_val}' to '{new_val}'."
                    )

        # Check content / attribute dependency mentioning old_val alongside subject/project
        if old_val_norm and len(old_val_norm) >= 3:
            if re.search(rf"\b{re.escape(old_val_norm)}\b", candidate.content.lower()):
                if candidate.claim.attribute == "dependency" or any(
                    kw in candidate.content.lower()
                    for kw in ("depends on", "relies on", "requires", "uses", "built on", "connects to")
                ):
                    ctx_rel = candidate.context.relation_to(old_mem.context)
                    if ctx_rel != "disjoint":
                        return (
                            f"Memory '{candidate.content}' references '{old_val}', "
                            f"which changed to '{new_val}' on '{old_mem.claim.subject}'."
                        )

        return None
