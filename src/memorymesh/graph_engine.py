"""NetworkX Knowledge Graph for MemoryMesh.

Nodes:
- Entity, Memory, Source, Event, Project, Context

Relationships:
- HAS_ATTRIBUTE, SUPERSEDED_BY, CONTRADICTS, SUPPORTED_BY,
  DERIVED_FROM, DEPENDS_ON, COEXISTS_WITH, BELONGS_TO
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from memorymesh.extractor import normalize_token
from memorymesh.models import (
    ContradictionRecord,
    GraphEdge,
    GraphEdgeType,
    GraphNodeType,
    MemoryNode,
    MemoryStatus,
)


class MemoryGraph:
    """Typed property graph built strictly from persisted memories, edges, and conflicts."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def rebuild(
        self,
        memories: list[MemoryNode],
        edges: list[GraphEdge],
        contradictions: list[ContradictionRecord],
    ) -> None:
        """Rebuild the full NetworkX graph from actual application records."""
        self.graph.clear()
        memories = [m for m in memories if m.status != MemoryStatus.DELETED]
        mem_by_id = {m.id: m for m in memories}

        for mem in memories:
            self._add_memory_subgraph(mem)

        # Persisted inter-memory edges
        for edge in edges:
            if edge.source_node_id in self.graph and edge.target_node_id in self.graph:
                self.graph.add_edge(
                    edge.source_node_id,
                    edge.target_node_id,
                    key=edge.id,
                    edge_type=edge.edge_type.value,
                    reason=edge.reason,
                    created_at=edge.created_at.isoformat(),
                )

        # Ensure superseded_by links exist as SUPERSEDED_BY edges
        for mem in memories:
            if mem.temporal.superseded_by and mem.temporal.superseded_by in mem_by_id:
                self._add_edge_if_missing(
                    mem.id,
                    mem.temporal.superseded_by,
                    GraphEdgeType.SUPERSEDED_BY,
                    reason="Historical memory superseded by newer version.",
                )

        # Ensure unresolved/resolved contradictions have CONTRADICTS edges
        for conf in contradictions:
            if (
                conf.incoming_memory_id in mem_by_id
                and conf.existing_memory_id in mem_by_id
            ):
                self._add_edge_if_missing(
                    conf.incoming_memory_id,
                    conf.existing_memory_id,
                    GraphEdgeType.CONTRADICTS,
                    reason=conf.explanation,
                )

        # Implicit entity-level DEPENDS_ON links between memories
        self._link_semantic_dependencies(memories)

    def _add_memory_subgraph(self, mem: MemoryNode) -> None:
        # 1. Memory node
        self.graph.add_node(
            mem.id,
            node_type=GraphNodeType.MEMORY.value,
            label=f"{mem.claim.subject}: {mem.claim.value}",
            status=mem.status.value,
            confidence=round(mem.confidence, 3),
            content=mem.content,
            attribute=mem.claim.attribute,
            value=mem.claim.value,
            context=mem.context.label(),
        )

        # 2. Entity node + HAS_ATTRIBUTE
        entity_node_id = f"entity:{normalize_token(mem.claim.subject)}"
        self.graph.add_node(
            entity_node_id,
            node_type=GraphNodeType.ENTITY.value,
            label=mem.claim.subject,
        )
        self._add_edge_if_missing(
            entity_node_id,
            mem.id,
            GraphEdgeType.HAS_ATTRIBUTE,
            reason=f"{mem.claim.subject} has attribute {mem.claim.attribute}={mem.claim.value}",
        )

        # 3. Source node(s) + SUPPORTED_BY
        for ev in mem.provenance.supporting_evidence:
            src_node_id = f"source:{ev.source_id}"
            self.graph.add_node(
                src_node_id,
                node_type=GraphNodeType.SOURCE.value,
                label=ev.source_id,
                source_type=ev.source_type.value,
                reliability=round(ev.reliability, 2),
            )
            self._add_edge_if_missing(
                mem.id,
                src_node_id,
                GraphEdgeType.SUPPORTED_BY,
                reason=f"Supported by {ev.source_id} ({ev.source_type.value})",
            )

        # 4. Context node + BELONGS_TO
        ctx_attrs = mem.context.normalized_attributes()
        if ctx_attrs:
            ctx_node_id = f"context:{mem.context.label()}"
            self.graph.add_node(
                ctx_node_id,
                node_type=GraphNodeType.CONTEXT.value,
                label=mem.context.label(),
                attributes=ctx_attrs,
            )
            self._add_edge_if_missing(
                mem.id,
                ctx_node_id,
                GraphEdgeType.BELONGS_TO,
                reason=f"Scoped to context [{mem.context.label()}]",
            )

        # 5. Project node + BELONGS_TO (explicit project dimension or Project-prefixed entity)
        project_name = ctx_attrs.get("project")
        if not project_name and mem.claim.subject.lower().startswith("project "):
            project_name = mem.claim.subject.lower()
        if project_name:
            proj_node_id = f"project:{project_name}"
            self.graph.add_node(
                proj_node_id,
                node_type=GraphNodeType.PROJECT.value,
                label=project_name.title(),
            )
            self._add_edge_if_missing(
                mem.id,
                proj_node_id,
                GraphEdgeType.BELONGS_TO,
                reason=f"Associated with project {project_name}",
            )

        # 6. Event node (if memory represents a transition/migration event) + DERIVED_FROM
        if mem.claim.event_name:
            event_node_id = f"event:{mem.id}"
            self.graph.add_node(
                event_node_id,
                node_type=GraphNodeType.EVENT.value,
                label=mem.claim.event_name,
                reason=mem.claim.reason or "",
            )
            self._add_edge_if_missing(
                mem.id,
                event_node_id,
                GraphEdgeType.DERIVED_FROM,
                reason=f"Result of event '{mem.claim.event_name}'",
            )

        # 7. Lineage DERIVED_FROM
        for parent_id in mem.provenance.derived_from:
            if parent_id in self.graph:
                self._add_edge_if_missing(
                    mem.id,
                    parent_id,
                    GraphEdgeType.DERIVED_FROM,
                    reason="Derived from upstream memory.",
                )

        # 8. Explicit DEPENDS_ON memory links
        for dep_mem_id in mem.depends_on_memory_ids:
            if dep_mem_id in self.graph:
                self._add_edge_if_missing(
                    mem.id,
                    dep_mem_id,
                    GraphEdgeType.DEPENDS_ON,
                    reason="Explicit memory dependency.",
                )

    def _link_semantic_dependencies(self, memories: list[MemoryNode]) -> None:
        """Connect memories declaring dependency specs (e.g., X depends on PostgreSQL) to matching technology/fact memories."""
        for mem in memories:
            if mem.status == MemoryStatus.REJECTED:
                continue
            for dep in mem.claim.dependencies:
                target_norm = normalize_token(dep.target_entity)
                # Connect to target entity node
                target_entity_id = f"entity:{target_norm}"
                if target_entity_id not in self.graph:
                    self.graph.add_node(
                        target_entity_id,
                        node_type=GraphNodeType.ENTITY.value,
                        label=dep.target_entity,
                    )
                self._add_edge_if_missing(
                    mem.id,
                    target_entity_id,
                    GraphEdgeType.DEPENDS_ON,
                    reason=f"{mem.claim.subject} depends on {dep.target_entity}",
                )

                # Connect to any memory whose value matches the dependency target (e.g., Project Alpha uses PostgreSQL)
                for candidate in memories:
                    if candidate.id == mem.id or candidate.status == MemoryStatus.REJECTED:
                        continue
                    if normalize_token(candidate.claim.value) == target_norm:
                        self._add_edge_if_missing(
                            mem.id,
                            candidate.id,
                            GraphEdgeType.DEPENDS_ON,
                            reason=f"{mem.claim.subject} relies on {candidate.claim.value} declared in {candidate.id}",
                        )

    def _add_edge_if_missing(
        self,
        source: str,
        target: str,
        edge_type: GraphEdgeType,
        reason: str,
    ) -> None:
        existing = self.graph.get_edge_data(source, target) or {}
        for attrs in existing.values():
            if attrs.get("edge_type") == edge_type.value:
                return
        self.graph.add_edge(
            source,
            target,
            edge_type=edge_type.value,
            reason=reason,
        )

    def get_dependents(self, memory_id: str) -> list[str]:
        """Return memory IDs that depend on `memory_id`."""
        if memory_id not in self.graph:
            return []
        result: list[str] = []
        for u, _, attrs in self.graph.in_edges(memory_id, data=True):
            if attrs.get("edge_type") == GraphEdgeType.DEPENDS_ON.value and u.startswith("mem_"):
                result.append(u)
        return sorted(set(result))

    def get_dependencies(self, memory_id: str) -> list[str]:
        """Return memory or entity IDs that `memory_id` depends on."""
        if memory_id not in self.graph:
            return []
        result: list[str] = []
        for _, v, attrs in self.graph.out_edges(memory_id, data=True):
            if attrs.get("edge_type") == GraphEdgeType.DEPENDS_ON.value:
                result.append(v)
        return sorted(set(result))

    def summary(self) -> dict[str, Any]:
        """Return counts of nodes by type and edges by relationship type."""
        node_counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            ntype = data.get("node_type", "Unknown")
            node_counts[ntype] = node_counts.get(ntype, 0) + 1

        edge_counts: dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            etype = data.get("edge_type", "Unknown")
            edge_counts[etype] = edge_counts.get(etype, 0) + 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_type": node_counts,
            "edges_by_type": edge_counts,
        }

    def to_serializable(
        self,
        allowed_node_types: set[str] | None = None,
        allowed_edge_types: set[str] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Export nodes and edges for interactive UI rendering."""
        nodes: list[dict[str, Any]] = []
        included_ids: set[str] = set()

        for node_id, data in self.graph.nodes(data=True):
            ntype = data.get("node_type", "Memory")
            if allowed_node_types and ntype not in allowed_node_types:
                continue
            included_ids.add(node_id)
            nodes.append({"id": node_id, **data})

        edges: list[dict[str, Any]] = []
        for u, v, data in self.graph.edges(data=True):
            etype = data.get("edge_type", "")
            if u not in included_ids or v not in included_ids:
                continue
            if allowed_edge_types and etype not in allowed_edge_types:
                continue
            edges.append(
                {
                    "source": u,
                    "target": v,
                    "edge_type": etype,
                    "reason": data.get("reason", ""),
                }
            )

        return {"nodes": nodes, "edges": edges}
