"""Comprehensive evaluation suite (55+ scenarios) and Append-Only Baseline comparison."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from memorymesh.config import MemoryMeshConfig
from memorymesh.engine import MemoryMesh
from memorymesh.models import (
    DecisionType,
    IngestionRequest,
    MemoryNode,
    SourceType,
)


@dataclass
class EvalStep:
    """A single ingestion step with ground-truth expectations."""

    scenario_id: str
    category: str
    request: IngestionRequest
    expected_decision: DecisionType
    expect_dependency_impact: bool = False
    expect_historical_preserved: bool = False


@dataclass
class RetrievalEvalCase:
    """A retrieval verification query with expected value and exclusion checks."""

    case_id: str
    dimension: str  # "temporal" | "context" | "dependency" | "conflict" | "provenance"
    query: str
    context: dict[str, str] = field(default_factory=dict)
    as_of: Optional[datetime] = None
    include_historical: bool = False
    expected_substring: str = ""
    forbidden_substring: Optional[str] = None


class AppendOnlyBaseline:
    """Naive append-only memory baseline (always stores every incoming fact)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def ingest(self, request: IngestionRequest) -> DecisionType:
        self.records.append(
            {
                "content": request.content,
                "source_id": request.source_id,
                "context": request.context,
            }
        )
        return DecisionType.ADD

    def query(self, text: str) -> list[dict[str, Any]]:
        tokens = set(text.lower().split())
        scored = []
        for rec in self.records:
            rec_tokens = set(rec["content"].lower().split())
            overlap = len(tokens & rec_tokens)
            if overlap > 0:
                scored.append((overlap, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:5]]


def build_benchmark_suite() -> tuple[list[EvalStep], list[RetrievalEvalCase]]:
    """Build 56 realistic scenarios covering all 13 required categories + retrieval checks."""
    t_2024_jan = datetime(2024, 1, 10, tzinfo=timezone.utc)
    t_2025_jan = datetime(2025, 1, 10, tzinfo=timezone.utc)
    t_2025_jun = datetime(2025, 6, 1, tzinfo=timezone.utc)
    t_2026_jan = datetime(2026, 1, 15, tzinfo=timezone.utc)
    t_2026_mar = datetime(2026, 3, 1, tzinfo=timezone.utc)
    t_2026_apr = datetime(2026, 4, 1, tzinfo=timezone.utc)

    steps: list[EvalStep] = [
        # --- 1. New facts (6) ---
        EvalStep("S01", "new_facts", IngestionRequest(content="Server A uses Python 3.10 in production.", source_id="audit:1", source_type=SourceType.SYSTEM_AUDIT, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S02", "new_facts", IngestionRequest(content="Project Alpha uses PostgreSQL.", source_id="doc:arch1", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S03", "new_facts", IngestionRequest(content="Auth Gateway runs Node.js 18 in production.", source_id="audit:2", source_type=SourceType.SYSTEM_AUDIT, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S04", "new_facts", IngestionRequest(content="Billing Service is hosted in us-east-1.", source_id="doc:infra", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S05", "new_facts", IngestionRequest(content="Search Cluster uses Elasticsearch.", source_id="tool:k8s", source_type=SourceType.TOOL_OBSERVATION, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S06", "new_facts", IngestionRequest(content="Analytics Pipeline owner is Priya.", source_id="user:pm", source_type=SourceType.USER_EXPLICIT, valid_from=t_2025_jan), DecisionType.ADD),

        # --- 2. Exact duplicates (4) ---
        EvalStep("S07", "exact_duplicates", IngestionRequest(content="Server A uses Python 3.10 in production.", source_id="audit:1", source_type=SourceType.SYSTEM_AUDIT), DecisionType.DUPLICATE),
        EvalStep("S08", "exact_duplicates", IngestionRequest(content="Project Alpha uses PostgreSQL.", source_id="doc:arch2", source_type=SourceType.AUTHORITATIVE_DOC), DecisionType.DUPLICATE),
        EvalStep("S09", "exact_duplicates", IngestionRequest(content="Billing Service is hosted in us-east-1.", source_id="tool:aws", source_type=SourceType.TOOL_OBSERVATION), DecisionType.DUPLICATE),
        EvalStep("S10", "exact_duplicates", IngestionRequest(content="Analytics Pipeline owner is Priya.", source_id="user:hr", source_type=SourceType.USER_EXPLICIT), DecisionType.DUPLICATE),

        # --- 3. Semantic duplicates (4) ---
        EvalStep("S11", "semantic_duplicates", IngestionRequest(content="In production, Server A runs Python 3.10.", source_id="tool:datadog", source_type=SourceType.TOOL_OBSERVATION), DecisionType.DUPLICATE),
        EvalStep("S12", "semantic_duplicates", IngestionRequest(content="Project Alpha uses Postgres.", source_id="user:dev1", source_type=SourceType.USER_EXPLICIT), DecisionType.DUPLICATE),
        EvalStep("S13", "semantic_duplicates", IngestionRequest(content="Auth Gateway runs Node 18 in prod.", source_id="tool:otel", source_type=SourceType.TOOL_OBSERVATION), DecisionType.DUPLICATE),
        EvalStep("S14", "semantic_duplicates", IngestionRequest(content="Search Cluster uses Elasticsearch.", source_id="audit:sec", source_type=SourceType.SYSTEM_AUDIT), DecisionType.DUPLICATE),

        # --- 4. Valid updates (5) ---
        EvalStep("S15", "valid_updates", IngestionRequest(content="Server A migrated to Python 3.12 in production because Python 3.10 reached EOL.", source_id="doc:rel", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_mar), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S16", "valid_updates", IngestionRequest(content="Auth Gateway upgraded from Node.js 18 to Node.js 20 in production.", source_id="doc:rel2", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_jan), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S17", "valid_updates", IngestionRequest(content="Analytics Pipeline owner changed from Priya to Arjun.", source_id="user:vp_eng", source_type=SourceType.USER_EXPLICIT, valid_from=t_2026_jan), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S18", "valid_updates", IngestionRequest(content="Billing Service moved to eu-west-1.", source_id="doc:ops", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_mar), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S19", "valid_updates", IngestionRequest(content="Search Cluster switched to OpenSearch because of licensing changes.", source_id="doc:adr7", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_mar), DecisionType.UPDATE, expect_historical_preserved=True),

        # --- 5. Historical changes / chain of updates (4) ---
        EvalStep("S20", "historical_changes", IngestionRequest(content="Cache Service uses Redis 6 in production.", source_id="audit:c1", source_type=SourceType.SYSTEM_AUDIT, valid_from=t_2024_jan), DecisionType.ADD),
        EvalStep("S21", "historical_changes", IngestionRequest(content="Cache Service upgraded to Redis 7 in production.", source_id="doc:c2", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2025_jun), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S22", "historical_changes", IngestionRequest(content="Cache Service migrated to Valkey in production.", source_id="doc:c3", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_mar), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S23", "historical_changes", IngestionRequest(content="Payment Worker uses Go 1.21 in production.", source_id="audit:pw1", source_type=SourceType.SYSTEM_AUDIT, valid_from=t_2025_jan), DecisionType.ADD),

        # --- 6. Contextual coexistence (6) ---
        EvalStep("S24", "contextual_coexistence", IngestionRequest(content="Server A uses Python 3.10 in testing.", source_id="user:qa1", source_type=SourceType.USER_EXPLICIT), DecisionType.COEXIST),
        EvalStep("S25", "contextual_coexistence", IngestionRequest(content="Server A uses Python 3.11 in staging.", source_id="user:qa2", source_type=SourceType.USER_EXPLICIT), DecisionType.COEXIST),
        EvalStep("S26", "contextual_coexistence", IngestionRequest(content="Auth Gateway runs Node.js 22 in development.", source_id="user:dev2", source_type=SourceType.USER_EXPLICIT), DecisionType.COEXIST),
        EvalStep("S27", "contextual_coexistence", IngestionRequest(content="Project Beta uses PostgreSQL.", source_id="doc:beta", source_type=SourceType.AUTHORITATIVE_DOC), DecisionType.ADD),
        EvalStep("S28", "contextual_coexistence", IngestionRequest(content="Cache Service uses Memcached in testing.", source_id="user:qa3", source_type=SourceType.USER_EXPLICIT), DecisionType.COEXIST),
        EvalStep("S29", "contextual_coexistence", IngestionRequest(content="Feature Flag Service uses PostgreSQL for Finance department.", source_id="doc:fin", source_type=SourceType.AUTHORITATIVE_DOC), DecisionType.ADD),

        # --- 7. Direct contradictions (5) ---
        EvalStep("S30", "direct_contradictions", IngestionRequest(content="Server A currently uses Python 3.9 in production.", source_id="user:ops1", source_type=SourceType.USER_EXPLICIT), DecisionType.CONFLICT),
        EvalStep("S31", "direct_contradictions", IngestionRequest(content="Auth Gateway currently uses Node.js 16 in production.", source_id="user:ops2", source_type=SourceType.USER_EXPLICIT), DecisionType.CONFLICT),
        EvalStep("S32", "direct_contradictions", IngestionRequest(content="Cache Service currently uses Memcached in production.", source_id="user:ops3", source_type=SourceType.USER_EXPLICIT), DecisionType.CONFLICT),
        EvalStep("S33", "direct_contradictions", IngestionRequest(content="Payment Worker currently uses Go 1.19 in production.", source_id="user:ops4", source_type=SourceType.USER_EXPLICIT), DecisionType.CONFLICT),
        EvalStep("S34", "direct_contradictions", IngestionRequest(content="Analytics Pipeline owner is Vikram.", source_id="user:ops5", source_type=SourceType.USER_EXPLICIT), DecisionType.CONFLICT),

        # --- 8. Conflicting sources (4) ---
        EvalStep("S35", "conflicting_sources", IngestionRequest(content="Order API uses MySQL in production.", source_id="doc:order_v1", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S36", "conflicting_sources", IngestionRequest(content="Order API uses DynamoDB in production.", source_id="tool:scanner_b", source_type=SourceType.TOOL_OBSERVATION, valid_from=t_2025_jan), DecisionType.CONFLICT),
        EvalStep("S37", "conflicting_sources", IngestionRequest(content="ML Worker runs on AWS in production.", source_id="doc:ml_infra", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2025_jan), DecisionType.ADD),
        EvalStep("S38", "conflicting_sources", IngestionRequest(content="ML Worker runs on Google Cloud in production.", source_id="user:ml_eng", source_type=SourceType.USER_EXPLICIT, valid_from=t_2025_jan), DecisionType.CONFLICT),

        # --- 9. Unreliable claims (5) ---
        EvalStep("S39", "unreliable_claims", IngestionRequest(content="Server A uses Python 2.7 in production.", source_id="chat:anonymous_rumor", source_type=SourceType.RUMOR), DecisionType.REJECT),
        EvalStep("S40", "unreliable_claims", IngestionRequest(content="Project Alpha uses Oracle DB.", source_id="unverified_blog_post", source_type=SourceType.UNVERIFIED), DecisionType.REJECT),
        EvalStep("S41", "unreliable_claims", IngestionRequest(content="Billing Service is hosted in ap-south-1.", source_id="rumor:slack_channel", source_type=SourceType.RUMOR), DecisionType.REJECT),
        EvalStep("S42", "unreliable_claims", IngestionRequest(content="Search Cluster uses Cassandra.", source_id="gossip:thread", source_type=SourceType.UNVERIFIED), DecisionType.REJECT),
        EvalStep("S43", "unreliable_claims", IngestionRequest(content="...", source_id="user:test", source_type=SourceType.USER_EXPLICIT), DecisionType.REJECT),

        # --- 10. Missing timestamps (3) ---
        EvalStep("S44", "missing_timestamps", IngestionRequest(content="Notification Service uses RabbitMQ in production.", source_id="user:arch", source_type=SourceType.USER_EXPLICIT, valid_from=None, valid_to=None), DecisionType.ADD),
        EvalStep("S45", "missing_timestamps", IngestionRequest(content="Notification Service migrated to Kafka in production.", source_id="doc:notif", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=None, valid_to=None), DecisionType.UPDATE, expect_historical_preserved=True),
        EvalStep("S46", "missing_timestamps", IngestionRequest(content="Notification Service uses RabbitMQ in testing.", source_id="user:qa4", source_type=SourceType.USER_EXPLICIT, valid_from=None, valid_to=None), DecisionType.COEXIST),

        # --- 11. Out-of-order events (3) ---
        EvalStep("S47", "out_of_order_events", IngestionRequest(content="Ledger Service uses PostgreSQL 16 in production.", source_id="audit:ledger_now", source_type=SourceType.SYSTEM_AUDIT, valid_from=t_2026_jan), DecisionType.ADD),
        EvalStep("S48", "out_of_order_events", IngestionRequest(content="Ledger Service used PostgreSQL 14 in production.", source_id="archive:ledger_old", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2024_jan, valid_to=t_2025_jun), DecisionType.COEXIST),
        EvalStep("S49", "out_of_order_events", IngestionRequest(content="Payment Worker used Go 1.18 in production.", source_id="archive:pw_old", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2024_jan, valid_to=t_2024_jan.replace(month=12)), DecisionType.COEXIST),

        # --- 12. Dependency changes (4) ---
        EvalStep("S50", "dependency_changes", IngestionRequest(content="Reporting Service depends on PostgreSQL.", source_id="doc:rep", source_type=SourceType.AUTHORITATIVE_DOC, context={"project": "project alpha"}), DecisionType.ADD),
        EvalStep("S51", "dependency_changes", IngestionRequest(content="Export Job depends on PostgreSQL.", source_id="doc:exp", source_type=SourceType.AUTHORITATIVE_DOC, context={"project": "project alpha"}), DecisionType.ADD),
        EvalStep("S52", "dependency_changes", IngestionRequest(content="Project Alpha migrated database to MongoDB because of scale.", source_id="doc:adr_db", source_type=SourceType.AUTHORITATIVE_DOC, valid_from=t_2026_apr), DecisionType.UPDATE, expect_dependency_impact=True, expect_historical_preserved=True),
        EvalStep("S53", "dependency_changes", IngestionRequest(content="Audit Trail depends on Elasticsearch.", source_id="doc:audit_dep", source_type=SourceType.AUTHORITATIVE_DOC), DecisionType.ADD),

        # --- 13. Ambiguous statements (4) ---
        EvalStep("S54", "ambiguous_statements", IngestionRequest(content="Maybe Server A uses Redis for caching in production.", source_id="agent:guess1", source_type=SourceType.AGENT_INFERENCE), DecisionType.NEEDS_REVIEW),
        EvalStep("S55", "ambiguous_statements", IngestionRequest(content="Billing Service probably runs on port 9090.", source_id="agent:guess2", source_type=SourceType.AGENT_INFERENCE), DecisionType.NEEDS_REVIEW),
        EvalStep("S56", "ambiguous_statements", IngestionRequest(content="I think Auth Gateway might use OAuth2 in staging.", source_id="user:intern", source_type=SourceType.USER_EXPLICIT), DecisionType.NEEDS_REVIEW),
        EvalStep("S57", "ambiguous_statements", IngestionRequest(content="Search Cluster possibly uses Kafka.", source_id="agent:guess3", source_type=SourceType.AGENT_INFERENCE), DecisionType.NEEDS_REVIEW),
    ]

    retrieval_cases: list[RetrievalEvalCase] = [
        RetrievalEvalCase("R01", "temporal", "What Python version does Server A currently use in production?", expected_substring="3.12", forbidden_substring="3.10"),
        RetrievalEvalCase("R02", "temporal", "What Python version did Server A use previously?", include_historical=True, expected_substring="3.10"),
        RetrievalEvalCase("R03", "context", "What Python version does Server A use in testing?", context={"environment": "testing"}, expected_substring="3.10", forbidden_substring="3.12"),
        RetrievalEvalCase("R04", "context", "What Python version does Server A use in staging?", context={"environment": "staging"}, expected_substring="3.11"),
        RetrievalEvalCase("R05", "temporal", "What database does Project Alpha currently use?", expected_substring="MongoDB", forbidden_substring="PostgreSQL"),
        RetrievalEvalCase("R06", "temporal", "What database was Project Alpha using in June 2025?", as_of=datetime(2025, 6, 15, tzinfo=timezone.utc), include_historical=True, expected_substring="PostgreSQL"),
        RetrievalEvalCase("R07", "dependency", "What memories depend on PostgreSQL?", expected_substring="Reporting Service"),
        RetrievalEvalCase("R08", "conflict", "Which memories are contradictory?", expected_substring="Order API"),
        RetrievalEvalCase("R09", "provenance", "Who provided the latest information about Server A Python version?", expected_substring="doc:rel"),
        RetrievalEvalCase("R10", "temporal", "Why was Server A Python version changed?", include_historical=True, expected_substring="eol"),
    ]

    return steps, retrieval_cases


def run_benchmark(mesh: Optional[MemoryMesh] = None) -> dict[str, Any]:
    """Execute the full 57-scenario benchmark and compare against AppendOnlyBaseline."""
    owns = mesh is None
    if mesh is None:
        mesh = MemoryMesh(MemoryMeshConfig.in_memory())
    else:
        mesh.reset()

    steps, retrieval_cases = build_benchmark_suite()
    baseline = AppendOnlyBaseline()

    y_true: list[str] = []
    y_pred: list[str] = []
    latencies_ms: list[float] = []
    per_category: dict[str, dict[str, int]] = {}
    scenario_logs: list[dict[str, Any]] = []
    dep_impact_checks = {"expected": 0, "detected": 0}
    historical_checks = {"expected": 0, "preserved": 0}
    missing_ts_no_fabrication = True

    for step in steps:
        t0 = time.perf_counter()
        decision = mesh.ingest(step.request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        baseline.ingest(step.request)

        expected = step.expected_decision.value
        predicted = decision.decision.value
        y_true.append(expected)
        y_pred.append(predicted)

        cat = per_category.setdefault(step.category, {"total": 0, "correct": 0})
        cat["total"] += 1
        if expected == predicted:
            cat["correct"] += 1

        if step.expect_dependency_impact:
            dep_impact_checks["expected"] += 1
            if len(decision.dependency_impacts) > 0:
                dep_impact_checks["detected"] += 1

        if step.expect_historical_preserved:
            historical_checks["expected"] += 1
            if decision.existing_memory_ids:
                old = mesh.db.get_memory(decision.existing_memory_ids[0])
                if old is not None and old.status.value == "historical":
                    historical_checks["preserved"] += 1

        if step.category == "missing_timestamps" and decision.memory is not None:
            if decision.memory.temporal.valid_from is not None:
                missing_ts_no_fabrication = False

        scenario_logs.append(
            {
                "id": step.scenario_id,
                "category": step.category,
                "statement": step.request.content,
                "expected": expected,
                "predicted": predicted,
                "match": expected == predicted,
                "latency_ms": round(elapsed_ms, 2),
                "reasoning": decision.reasoning,
            }
        )

    # Classification metrics
    total = len(y_true)
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    decision_accuracy = correct / total if total else 0.0

    labels = sorted({d.value for d in DecisionType})
    per_class_f1: dict[str, float] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class_f1[lbl] = round(f1, 4)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    # Contradiction-specific precision/recall/false-positive rate
    c_tp = sum(1 for t, p in zip(y_true, y_pred) if t == "CONFLICT" and p == "CONFLICT")
    c_fp = sum(1 for t, p in zip(y_true, y_pred) if t != "CONFLICT" and p == "CONFLICT")
    c_fn = sum(1 for t, p in zip(y_true, y_pred) if t == "CONFLICT" and p != "CONFLICT")
    c_tn = sum(1 for t, p in zip(y_true, y_pred) if t != "CONFLICT" and p != "CONFLICT")

    conflict_precision = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
    conflict_recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
    conflict_f1 = (
        2 * conflict_precision * conflict_recall / (conflict_precision + conflict_recall)
        if (conflict_precision + conflict_recall)
        else 0.0
    )
    false_positive_conflict_rate = c_fp / (c_fp + c_tn) if (c_fp + c_tn) else 0.0

    # Retrieval evaluation
    retrieval_results = []
    temporal_total = temporal_pass = 0
    context_total = context_pass = 0
    overall_ret_pass = 0

    for rc in retrieval_cases:
        res = mesh.query(
            rc.query,
            context=rc.context,
            as_of=rc.as_of,
            include_historical=rc.include_historical,
            top_k=5,
        )
        top_text = " ".join([res.answer] + [h.memory.content for h in res.hits[:2]]).lower()
        has_expected = rc.expected_substring.lower() in top_text
        # For forbidden check, check the top hit + answer specifically (so stale fact isn't returned as current truth)
        primary_text = (res.hits[0].memory.content if res.hits else res.answer).lower()
        no_forbidden = (
            True
            if not rc.forbidden_substring
            else rc.forbidden_substring.lower() not in primary_text
        )
        passed = has_expected and no_forbidden
        if passed:
            overall_ret_pass += 1
        if rc.dimension == "temporal":
            temporal_total += 1
            if passed:
                temporal_pass += 1
        if rc.dimension == "context":
            context_total += 1
            if passed:
                context_pass += 1

        retrieval_results.append(
            {
                "id": rc.case_id,
                "dimension": rc.dimension,
                "query": rc.query,
                "passed": passed,
                "answer": res.answer,
            }
        )

    # Provenance completeness across stored memories
    stored_memories: list[MemoryNode] = mesh.db.list_memories()
    complete_prov = sum(
        1
        for m in stored_memories
        if m.provenance.original_statement
        and m.provenance.source_id
        and m.provenance.recorded_timestamp is not None
        and len(m.provenance.supporting_evidence) >= 1
    )
    provenance_completeness = (
        complete_prov / len(stored_memories) if stored_memories else 1.0
    )

    # Baseline comparison metrics (AppendOnlyBaseline predicts ADD for everything)
    baseline_correct = sum(1 for t in y_true if t == "ADD")
    baseline_accuracy = baseline_correct / total if total else 0.0
    # Baseline returns stale/rejected facts because it never tracks status/history
    baseline_temporal_pass = 0
    for rc in retrieval_cases:
        if rc.dimension == "temporal":
            b_hits = baseline.query(rc.query)
            if b_hits and rc.expected_substring.lower() in b_hits[0]["content"].lower():
                if not rc.forbidden_substring or rc.forbidden_substring.lower() not in b_hits[0]["content"].lower():
                    baseline_temporal_pass += 1

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    report = {
        "total_scenarios": total,
        "decision_accuracy": round(decision_accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "contradiction_precision": round(conflict_precision, 4),
        "contradiction_recall": round(conflict_recall, 4),
        "contradiction_f1": round(conflict_f1, 4),
        "false_positive_conflict_rate": round(false_positive_conflict_rate, 4),
        "temporal_retrieval_accuracy": round(temporal_pass / temporal_total, 4) if temporal_total else 0.0,
        "context_retrieval_accuracy": round(context_pass / context_total, 4) if context_total else 0.0,
        "overall_retrieval_accuracy": round(overall_ret_pass / len(retrieval_cases), 4),
        "provenance_completeness": round(provenance_completeness, 4),
        "dependency_detection_rate": round(
            dep_impact_checks["detected"] / dep_impact_checks["expected"], 4
        )
        if dep_impact_checks["expected"]
        else 1.0,
        "historical_preservation_rate": round(
            historical_checks["preserved"] / historical_checks["expected"], 4
        )
        if historical_checks["expected"]
        else 1.0,
        "missing_timestamps_uninvented": missing_ts_no_fabrication,
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
        "baseline_comparison": {
            "baseline_name": "AppendOnlyMemoryBaseline",
            "baseline_decision_accuracy": round(baseline_accuracy, 4),
            "memorymesh_decision_accuracy": round(decision_accuracy, 4),
            "baseline_temporal_retrieval_accuracy": round(baseline_temporal_pass / temporal_total, 4) if temporal_total else 0.0,
            "memorymesh_temporal_retrieval_accuracy": round(temporal_pass / temporal_total, 4) if temporal_total else 0.0,
            "baseline_contradictions_detected": 0,
            "memorymesh_contradictions_detected": c_tp,
            "baseline_stored_records": len(baseline.records),
            "memorymesh_active_records": len([m for m in stored_memories if m.status.value == "active"]),
        },
        "per_category": per_category,
        "per_class_f1": per_class_f1,
        "scenario_logs": scenario_logs,
        "retrieval_results": retrieval_results,
    }

    if owns:
        mesh.close()
    return report


def main() -> None:
    report = run_benchmark()
    print("=" * 72)
    print(f"MemoryMesh Benchmark Report ({report['total_scenarios']} Scenarios)")
    print("=" * 72)
    for k in (
        "decision_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "contradiction_precision",
        "contradiction_recall",
        "contradiction_f1",
        "false_positive_conflict_rate",
        "temporal_retrieval_accuracy",
        "context_retrieval_accuracy",
        "overall_retrieval_accuracy",
        "provenance_completeness",
        "mean_latency_ms",
        "p95_latency_ms",
    ):
        print(f"  {k:34s}: {report[k]}")
    print("\nBaseline Comparison:")
    for k, v in report["baseline_comparison"].items():
        print(f"  {k:38s}: {v}")


if __name__ == "__main__":
    main()
