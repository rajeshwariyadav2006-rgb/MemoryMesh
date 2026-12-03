"""One-click Hackathon Live Demonstration for MemoryMesh."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from memorymesh.config import MemoryMeshConfig
from memorymesh.engine import MemoryMesh
from memorymesh.models import IngestionRequest, SourceType


@dataclass
class DemoStepResult:
    """Structured output of a single hackathon demonstration step."""

    step_number: int
    title: str
    category: str
    input_summary: str
    outcome: str
    reasoning: str
    details: dict[str, Any] = field(default_factory=dict)


def run_hackathon_demo(mesh: Optional[MemoryMesh] = None, reset_first: bool = True) -> list[DemoStepResult]:
    """Execute the complete 10-step live demonstration through the real backend."""
    owns_mesh = mesh is None
    if mesh is None:
        mesh = MemoryMesh(MemoryMeshConfig.in_memory())

    if reset_first:
        mesh.reset()

    results: list[DemoStepResult] = []

    # Step 1: Initial memory creation
    d1 = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in production.",
            source_id="infra:ansible_audit",
            source_type=SourceType.SYSTEM_AUDIT,
            valid_from=datetime(2025, 1, 15, tzinfo=timezone.utc),
        )
    )
    d1_proj = mesh.ingest(
        IngestionRequest(
            content="Project Alpha uses PostgreSQL.",
            source_id="arch:design_doc",
            source_type=SourceType.AUTHORITATIVE_DOC,
            valid_from=datetime(2025, 2, 1, tzinfo=timezone.utc),
        )
    )
    d1_dep = mesh.ingest(
        IngestionRequest(
            content="Reporting Service depends on PostgreSQL.",
            source_id="arch:service_catalog",
            source_type=SourceType.AUTHORITATIVE_DOC,
            context={"project": "project alpha"},
            depends_on=[d1_proj.memory.id] if d1_proj.memory else [],
        )
    )
    results.append(
        DemoStepResult(
            step_number=1,
            title="Initial Memory Creation & Dependency Registration",
            category="ADD",
            input_summary="Server A uses Python 3.10 in production | Project Alpha uses PostgreSQL | Reporting Service depends on PostgreSQL",
            outcome=f"{d1.decision.value}, {d1_proj.decision.value}, {d1_dep.decision.value}",
            reasoning=d1.reasoning,
            details={
                "memory_ids": [
                    m.id for m in (d1.memory, d1_proj.memory, d1_dep.memory) if m is not None
                ]
            },
        )
    )

    # Step 2 & 3: Updating an existing memory & preserving historical information (+ dependency cascade)
    d2 = mesh.ingest(
        IngestionRequest(
            content="Server A migrated to Python 3.12 in production because Python 3.10 reached end-of-life.",
            source_id="ops:release_notes_v4",
            source_type=SourceType.AUTHORITATIVE_DOC,
            valid_from=datetime(2026, 3, 1, tzinfo=timezone.utc),
        )
    )
    d2_db = mesh.ingest(
        IngestionRequest(
            content="Project Alpha migrated database to MongoDB because of horizontal scaling requirements.",
            source_id="arch:adr_042",
            source_type=SourceType.AUTHORITATIVE_DOC,
            valid_from=datetime(2026, 4, 1, tzinfo=timezone.utc),
        )
    )
    results.append(
        DemoStepResult(
            step_number=2,
            title="Bitemporal Memory Update & Historical Preservation",
            category="UPDATE",
            input_summary="Server A migrated to Python 3.12 in production because Python 3.10 reached end-of-life.",
            outcome=f"{d2.decision.value} (superseded {d2.existing_memory_ids})",
            reasoning=d2.reasoning,
            details={
                "new_memory_id": d2.memory.id if d2.memory else None,
                "superseded_ids": d2.existing_memory_ids,
            },
        )
    )
    results.append(
        DemoStepResult(
            step_number=3,
            title="Dependency Intelligence Cascade Alert",
            category="DEPENDENCY_IMPACT",
            input_summary="Project Alpha migrated database to MongoDB because of horizontal scaling requirements.",
            outcome=f"{d2_db.decision.value} -> {len(d2_db.dependency_impacts)} dependent memory flagged",
            reasoning=d2_db.reasoning,
            details={
                "impacts": [i.model_dump(mode="json") for i in d2_db.dependency_impacts],
            },
        )
    )

    # Step 4: Context-dependent coexistence
    d4 = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 3.10 in testing.",
            source_id="qa:alice",
            source_type=SourceType.USER_EXPLICIT,
        )
    )
    results.append(
        DemoStepResult(
            step_number=4,
            title="Context-Dependent Coexistence (Production vs Testing)",
            category="COEXIST",
            input_summary="Server A uses Python 3.10 in testing.",
            outcome=d4.decision.value,
            reasoning=d4.reasoning,
            details={"context": d4.incoming_context.attributes},
        )
    )

    # Step 5: Semantic duplicate with source corroboration
    d5 = mesh.ingest(
        IngestionRequest(
            content="In production, Server A runs Python 3.12.",
            source_id="monitor:datadog_agent",
            source_type=SourceType.TOOL_OBSERVATION,
        )
    )
    results.append(
        DemoStepResult(
            step_number=5,
            title="Duplicate Detection & Independent Corroboration",
            category="DUPLICATE",
            input_summary="In production, Server A runs Python 3.12.",
            outcome=d5.decision.value,
            reasoning=d5.reasoning,
            details={"corroborated_memory_id": d5.existing_memory_ids},
        )
    )

    # Step 6: Detecting a genuine contradiction
    d6 = mesh.ingest(
        IngestionRequest(
            content="Server A currently uses Python 3.9 in production.",
            source_id="ops:bob_manual_note",
            source_type=SourceType.USER_EXPLICIT,
        )
    )
    results.append(
        DemoStepResult(
            step_number=6,
            title="Genuine Contradiction Detection",
            category="CONFLICT",
            input_summary="Server A currently uses Python 3.9 in production.",
            outcome=f"{d6.decision.value} ({len(d6.contradictions)} conflict record created)",
            reasoning=d6.reasoning,
            details={
                "contradiction_ids": [c.id for c in d6.contradictions],
                "severity": d6.contradictions[0].severity if d6.contradictions else None,
            },
        )
    )

    # Step 7: Identifying unreliable information + ambiguous review
    d7 = mesh.ingest(
        IngestionRequest(
            content="Server A uses Python 2.7 in production.",
            source_id="chat:anonymous_rumor",
            source_type=SourceType.RUMOR,
        )
    )
    d7_review = mesh.ingest(
        IngestionRequest(
            content="Maybe Server A uses Redis for caching in production.",
            source_id="assistant:planner_agent",
            source_type=SourceType.AGENT_INFERENCE,
        )
    )
    results.append(
        DemoStepResult(
            step_number=7,
            title="Unreliable Claim Rejection & Ambiguous Claim Review",
            category="REJECT + NEEDS_REVIEW",
            input_summary="Rumor: Python 2.7 | Hedged: Maybe Server A uses Redis",
            outcome=f"Rumor={d7.decision.value}, Hedged={d7_review.decision.value}",
            reasoning=f"{d7.reasoning} || {d7_review.reasoning}",
            details={
                "rejected_reason": d7.reasoning,
                "review_memory_id": d7_review.memory.id if d7_review.memory else None,
            },
        )
    )

    # Step 8: Manual conflict resolution
    resolved_info = {}
    if d6.contradictions:
        conf_id = d6.contradictions[0].id
        resolved = mesh.resolve_conflict(
            contradiction_id=conf_id,
            resolution="keep_existing",
            resolver_id="principal_sre:carol",
            notes="Verified via Ansible & Datadog telemetry that production runs Python 3.12.",
        )
        resolved_info = {"contradiction_id": conf_id, "status": resolved.status}
    results.append(
        DemoStepResult(
            step_number=8,
            title="Manual Conflict Resolution (Provenance-Guided)",
            category="RESOLUTION",
            input_summary="Resolve Python 3.9 vs 3.12 conflict -> keep_existing",
            outcome=resolved_info.get("status", "none"),
            reasoning="Kept authoritative & corroborated Python 3.12; rejected conflicting Python 3.9 claim.",
            details=resolved_info,
        )
    )

    # Step 9: Current-state & Historical retrieval
    q_curr = mesh.query("What Python version does Server A currently use in production?")
    q_prev = mesh.query("What Python version did Server A use previously?")
    q_test = mesh.query("What Python version is used in testing?")
    q_why = mesh.query("Why was Server A Python version changed?")
    results.append(
        DemoStepResult(
            step_number=9,
            title="Context-Aware & Temporal Retrieval Verification",
            category="RETRIEVAL",
            input_summary="Current (prod) / Previous / Testing / Rationale queries",
            outcome=(
                f"Current={q_curr.hits[0].memory.claim.value if q_curr.hits else 'none'}, "
                f"Previous={q_prev.hits[0].memory.claim.value if q_prev.hits else 'none'}, "
                f"Testing={q_test.hits[0].memory.claim.value if q_test.hits else 'none'}"
            ),
            reasoning=q_why.answer,
            details={
                "current_answer": q_curr.answer,
                "previous_answer": q_prev.answer,
                "testing_answer": q_test.answer,
                "why_answer": q_why.answer,
            },
        )
    )

    # Step 10: Knowledge Graph verification
    g_summary = mesh.graph.summary()
    results.append(
        DemoStepResult(
            step_number=10,
            title="Memory Knowledge Graph Inspection",
            category="GRAPH",
            input_summary="NetworkX graph built from live memories, sources, contexts, events, dependencies",
            outcome=f"{g_summary['total_nodes']} nodes, {g_summary['total_edges']} edges",
            reasoning=f"Nodes: {g_summary['nodes_by_type']} | Edges: {g_summary['edges_by_type']}",
            details=g_summary,
        )
    )

    if owns_mesh:
        mesh.close()
    return results


def main() -> None:
    """CLI entrypoint for running the MemoryMesh 10-step hackathon demonstration."""
    print("=" * 72)
    print("MemoryMesh: Conflict-Aware Long-Term AI Memory - Live 10-Step Demo")
    print("=" * 72)
    steps = run_hackathon_demo()
    for step in steps:
        print(f"\n[Step {step.step_number}] {step.title} ({step.category})")
        print(f"  Input   : {step.input_summary}")
        print(f"  Outcome : {step.outcome}")
        print(f"  Reason  : {step.reasoning}")
    print("\nDemo completed cleanly through real backend.")


if __name__ == "__main__":
    main()
