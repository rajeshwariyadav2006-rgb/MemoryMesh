"""Streamlit page views for all 9 MemoryMesh dashboard sections + Hackathon Demo."""

from __future__ import annotations

from datetime import datetime, time, timezone
from typing import Any

import pandas as pd
import streamlit as st

from memorymesh.demo import run_hackathon_demo
from memorymesh.engine import MemoryMesh
from memorymesh.evaluation import run_benchmark
from memorymesh.models import (
    GraphEdgeType,
    GraphNodeType,
    IngestionRequest,
    MemoryStatus,
    SourceType,
)
from memorymesh.ui.components import decision_badge, render_interactive_graph


def render_overview(mesh: MemoryMesh) -> None:
    st.header("Overview Dashboard")
    st.caption("Real-time intelligence metrics across bitemporal memories, conflicts, provenance, and graph topology.")

    stats = mesh.stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Memories", stats["total_memories"])
    c2.metric("Active Memories", stats["active_memories"])
    c3.metric("Historical Memories", stats["historical_memories"])
    c4.metric("Unresolved Conflicts", stats["unresolved_conflicts"])
    c5.metric("Pending Reviews", stats["pending_reviews"])

    c6, c7, c8 = st.columns(3)
    g_sum = stats["graph_summary"]
    c6.metric("Graph Nodes / Edges", f"{g_sum['total_nodes']} / {g_sum['total_edges']}")
    c7.metric("Rejected Claims", stats["rejected_count"])
    c8.metric(
        "Inference & Vector Stack",
        f"{stats['embedding_backend'].replace(' (lazy)', '')} | Ollama: {'ON' if stats['ollama_connected'] else 'Fallback Rules'}",
    )

    st.divider()
    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        st.subheader("Recent Memory Decisions")
        decisions = mesh.db.list_decisions(limit=12)
        if not decisions:
            st.info("No decisions recorded yet. Use **Add Memory** or run the **Hackathon Demo**.")
        else:
            for dec in decisions[:8]:
                st.markdown(
                    f"{decision_badge(dec.decision.value)} &nbsp; **{dec.incoming_statement}** "
                    f"<br/><span class='mm-muted'>{dec.reasoning[:180]} "
                    f"({dec.latency_ms:.1f} ms)</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")

    with col_right:
        st.subheader("Source Reliability Statistics")
        src_stats = stats["source_reliability_stats"]
        if not src_stats:
            st.info("No source provenance records yet.")
        else:
            rows = [
                {
                    "Source Type": k,
                    "Memories": v["count"],
                    "Avg Reliability": v["avg_reliability"],
                    "Avg Confidence": v["avg_confidence"],
                }
                for k, v in src_stats.items()
            ]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df.set_index("Source Type")[["Avg Reliability", "Avg Confidence"]])


def render_add_memory(mesh: MemoryMesh) -> None:
    st.header("Add Memory (Preview Before Commit)")
    st.caption("Natural-language ingestion with AI fact extraction, decision preview, and dependency impact checks.")

    # Initialize form state defaults
    st.session_state.setdefault("add_mem_content", "")
    st.session_state.setdefault("add_mem_source_id", "user:architect")
    st.session_state.setdefault("add_mem_source_type", SourceType.USER_EXPLICIT.value)
    st.session_state.setdefault("add_mem_env", "")

    # Quick-Fill Preset Buttons for Evaluators / Judges
    st.markdown("**Quick-Fill Demo Presets:**")
    p1, p2, p3 = st.columns(3)
    if p1.button("Migration Update", use_container_width=True):
        st.session_state["add_mem_content"] = (
            "Server A migrated to Python 3.13 in production because Python 3.12 reached end-of-life."
        )
        st.session_state["add_mem_source_id"] = "ops:release_notes_v5"
        st.session_state["add_mem_source_type"] = SourceType.AUTHORITATIVE_DOC.value
        st.session_state["add_mem_env"] = "production"
        st.rerun()

    if p2.button("Testing Coexist", use_container_width=True):
        st.session_state["add_mem_content"] = "Server A uses Python 3.11 in staging."
        st.session_state["add_mem_source_id"] = "qa:lead"
        st.session_state["add_mem_source_type"] = SourceType.USER_EXPLICIT.value
        st.session_state["add_mem_env"] = "staging"
        st.rerun()

    if p3.button("Conflicting Claim", use_container_width=True):
        st.session_state["add_mem_content"] = "Server A currently uses Python 3.8 in production."
        st.session_state["add_mem_source_id"] = "ops:manual_note"
        st.session_state["add_mem_source_type"] = SourceType.USER_EXPLICIT.value
        st.session_state["add_mem_env"] = "production"
        st.rerun()

    with st.form("add_memory_form"):
        content = st.text_area(
            "Memory Statement",
            key="add_mem_content",
            placeholder="e.g., Server A migrated to Python 3.12 in production because Python 3.10 reached end-of-life.",
            height=90,
        )
        col1, col2 = st.columns(2)
        with col1:
            source_id = st.text_input("Source Identifier", key="add_mem_source_id")
            source_type = st.selectbox(
                "Source Type",
                options=[s.value for s in SourceType],
                key="add_mem_source_type",
            )
            env_ctx = st.text_input(
                "Context: Environment (optional)",
                key="add_mem_env",
                placeholder="production / testing / staging",
            )
        with col2:
            proj_ctx = st.text_input("Context: Project (optional)", placeholder="project alpha")
            loc_ctx = st.text_input("Context: Location / Region (optional)", placeholder="us-east-1")
            dept_ctx = st.text_input("Context: Department / App (optional)", placeholder="engineering")

        tcol1, tcol2 = st.columns(2)
        with tcol1:
            use_valid_from = st.checkbox("Provide explicit valid_from date", value=False)
            valid_from_date = st.date_input("valid_from date", disabled=not use_valid_from)
        with tcol2:
            use_valid_to = st.checkbox("Provide explicit valid_to date", value=False)
            valid_to_date = st.date_input("valid_to date", disabled=not use_valid_to)

        all_mems = mesh.db.list_memories()
        active_options = {
            f"{m.id}: {m.content[:65]}": m.id
            for m in all_mems
            if m.status == MemoryStatus.ACTIVE
        }
        selected_deps = st.multiselect(
            "Explicitly Depends On Memories (optional)",
            options=list(active_options.keys()),
        )

        preview_btn = st.form_submit_button("Analyze & Preview Decision", type="primary")

    if preview_btn:
        if not content.strip():
            st.warning("Please enter a memory statement.")
        else:
            ctx: dict[str, str] = {}
            if env_ctx.strip():
                ctx["environment"] = env_ctx.strip()
            if proj_ctx.strip():
                ctx["project"] = proj_ctx.strip()
            if loc_ctx.strip():
                ctx["location"] = loc_ctx.strip()
            if dept_ctx.strip():
                ctx["department"] = dept_ctx.strip()

            vf = (
                datetime.combine(valid_from_date, time.min, tzinfo=timezone.utc)
                if use_valid_from
                else None
            )
            vt = (
                datetime.combine(valid_to_date, time.min, tzinfo=timezone.utc)
                if use_valid_to
                else None
            )

            req = IngestionRequest(
                content=content,
                source_id=source_id.strip() or "user:default",
                source_type=SourceType(source_type),
                context=ctx,
                valid_from=vf,
                valid_to=vt,
                depends_on=[active_options[k] for k in selected_deps],
            )
            st.session_state["pending_decision"] = mesh.preview_ingest(req)

    pending = st.session_state.get("pending_decision")
    if pending is not None:
        st.subheader("Decision Preview")
        st.markdown(
            f"Classification: {decision_badge(pending.decision.value)} &nbsp; "
            f"(Latency: `{pending.latency_ms:.2f} ms` | Human Review Required: `{pending.requires_human_review}`)",
            unsafe_allow_html=True,
        )
        st.info(pending.reasoning)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Structured Fact Preview**")
            st.json(pending.incoming_fact.model_dump(mode="json"))
            st.markdown("**Context Scope**")
            st.json(pending.incoming_context.attributes)
        with c2:
            st.markdown("**Confidence Dimensions**")
            st.json(pending.confidence_dimensions.model_dump(mode="json"))
            st.markdown("**Proposed Memory Changes**")
            for ch in pending.proposed_changes:
                st.write(f"- `{ch.action}`: {ch.description}")

        if pending.dependency_impacts:
            st.warning(f"{len(pending.dependency_impacts)} downstream dependent memory(ies) will be flagged for re-evaluation!")
            for imp in pending.dependency_impacts:
                st.write(f"- [{imp.dependent_memory_id}] {imp.dependent_content} — {imp.explanation}")

        col_commit, col_discard = st.columns([1, 4])
        if col_commit.button("Confirm & Commit to MemoryMesh", type="primary"):
            committed = mesh.commit_decision(pending)
            st.session_state["pending_decision"] = None
            st.success(f"Committed decision `{committed.decision.value}` cleanly.")
            st.rerun()
        if col_discard.button("Discard Preview"):
            st.session_state["pending_decision"] = None
            st.rerun()


def render_decision_intelligence(mesh: MemoryMesh) -> None:
    st.header("Decision Intelligence")
    st.caption("Full audit trail of Memory Decision Engine classifications, matching evidence, and proposed changes.")

    decisions = mesh.db.list_decisions(limit=100)
    if not decisions:
        st.info("No ingestion decisions recorded yet.")
        return

    filter_type = st.multiselect(
        "Filter by Decision Type",
        options=["ADD", "UPDATE", "COEXIST", "DUPLICATE", "CONFLICT", "REJECT", "NEEDS_REVIEW"],
    )

    for dec in decisions:
        if filter_type and dec.decision.value not in filter_type:
            continue
        title = f"[{dec.decision.value}] {dec.incoming_statement[:85]}"
        with st.expander(title, expanded=False):
            st.markdown(
                f"{decision_badge(dec.decision.value)} &nbsp; `Decision ID: {dec.decision_id}` | "
                f"`Latency: {dec.latency_ms:.2f} ms` | `Human Review: {dec.requires_human_review}`",
                unsafe_allow_html=True,
            )
            st.write("**Reasoning:**", dec.reasoning)
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Extracted Fact:**")
                st.json(dec.incoming_fact.model_dump(mode="json"))
                st.write("**Supporting Evidence:**")
                for ev in dec.supporting_evidence:
                    st.write(f"- {ev}")
            with col2:
                st.write("**Confidence Dimensions:**")
                st.json(dec.confidence_dimensions.model_dump(mode="json"))
                st.write("**Matched Existing Memories:**")
                if dec.existing_memories_summary:
                    st.json(dec.existing_memories_summary)
                else:
                    st.caption("None")
            st.write("**Proposed / Executed Changes:**")
            for ch in dec.proposed_changes:
                st.write(f"- `{ch.action}` -> {ch.description}")


def render_conflict_center(mesh: MemoryMesh) -> None:
    st.header("Conflict & Review Center")
    st.caption("Compare conflicting claims, temporal overlap, source reliability, and resolve conflicts or pending reviews.")

    tab_conflicts, tab_reviews, tab_deps = st.tabs(
        ["Contradictions", "Pending Human Reviews", "Dependency Re-Evaluation"]
    )

    with tab_conflicts:
        show_all = st.checkbox("Show resolved contradictions as well", value=False)
        conflicts = mesh.db.list_contradictions(only_unresolved=not show_all)
        if not conflicts:
            st.success("No unresolved contradictions in MemoryMesh.")
        for conf in conflicts:
            inc = mesh.db.get_memory(conf.incoming_memory_id)
            ext = mesh.db.get_memory(conf.existing_memory_id)
            with st.expander(
                f"[{conf.status.upper()} | {conf.severity.upper()}] Conflict {conf.id}: "
                f"{ext.content if ext else conf.existing_memory_id} vs {inc.content if inc else conf.incoming_memory_id}",
                expanded=(conf.status == "unresolved"),
            ):
                st.write("**Explanation:**", conf.explanation)
                st.write("**Temporal Overlap:**", conf.temporal_overlap)
                st.write("**Context Comparison:**", conf.context_comparison)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("##### Existing Memory")
                    if ext:
                        st.write(f"**ID:** `{ext.id}` | **Status:** `{ext.status.value}`")
                        st.write(f"**Statement:** {ext.content}")
                        st.write(
                            f"**Source:** `{ext.provenance.source_id}` ({ext.provenance.source_type.value}, "
                            f"reliability={ext.provenance.source_reliability:.2f})"
                        )
                        st.write(f"**Confidence:** `{ext.confidence:.2f}`")
                with c2:
                    st.markdown("##### Incoming Memory")
                    if inc:
                        st.write(f"**ID:** `{inc.id}` | **Status:** `{inc.status.value}`")
                        st.write(f"**Statement:** {inc.content}")
                        st.write(
                            f"**Source:** `{inc.provenance.source_id}` ({inc.provenance.source_type.value}, "
                            f"reliability={inc.provenance.source_reliability:.2f})"
                        )
                        st.write(f"**Confidence:** `{inc.confidence:.2f}`")

                if conf.status == "unresolved":
                    notes = st.text_input("Resolution Notes", key=f"notes_{conf.id}")
                    b1, b2, b3 = st.columns(3)
                    if b1.button("Accept Incoming (Supersede Existing)", key=f"acc_{conf.id}"):
                        mesh.resolve_conflict(conf.id, "accept_incoming", notes=notes)
                        st.rerun()
                    if b2.button("Keep Existing (Reject Incoming)", key=f"keep_{conf.id}"):
                        mesh.resolve_conflict(conf.id, "keep_existing", notes=notes)
                        st.rerun()
                    if b3.button("Mark Coexistent", key=f"coex_{conf.id}"):
                        mesh.resolve_conflict(conf.id, "coexist", notes=notes)
                        st.rerun()
                else:
                    st.caption(f"Resolved: {conf.status} ({conf.resolution_notes})")

    with tab_reviews:
        pending_mems = mesh.db.list_memories(status=MemoryStatus.PENDING_REVIEW.value)
        if not pending_mems:
            st.success("No memories pending manual review.")
        for pm in pending_mems:
            with st.expander(f"[{pm.id}] {pm.content}", expanded=True):
                st.write(f"**Source:** `{pm.provenance.source_id}` ({pm.provenance.source_type.value})")
                st.write(f"**Confidence:** `{pm.confidence:.2f}` | **Uncertainty markers:** {pm.claim.uncertainty_markers}")
                c1, c2 = st.columns(2)
                if c1.button("Approve & Activate", key=f"app_{pm.id}"):
                    mesh.resolve_pending_review(pm.id, approve=True)
                    st.rerun()
                if c2.button("Reject Claim", key=f"rej_{pm.id}"):
                    mesh.resolve_pending_review(pm.id, approve=False)
                    st.rerun()

    with tab_deps:
        impacts = mesh.db.list_dependency_impacts()
        if not impacts:
            st.info("No dependency cascade impacts recorded.")
        for imp in impacts:
            with st.expander(f"[{imp.impact_status.upper()}] {imp.dependent_content}", expanded=(imp.impact_status == "needs_reevaluation")):
                st.write("**Explanation:**", imp.explanation)
                st.write(f"**Triggered by memory:** `{imp.source_memory_id}` | **Dependent memory:** `{imp.dependent_memory_id}`")
                if imp.impact_status == "needs_reevaluation":
                    c1, c2 = st.columns(2)
                    if c1.button("Mark Re-evaluated & Resolved", key=f"dep_res_{imp.id}"):
                        mesh.resolve_dependency_impact(imp.id, status="resolved")
                        st.rerun()
                    if c2.button("Mark Unaffected", key=f"dep_un_{imp.id}"):
                        mesh.resolve_dependency_impact(imp.id, status="unaffected")
                        st.rerun()


def render_memory_graph(mesh: MemoryMesh) -> None:
    st.header("Memory Knowledge Graph")
    st.caption("Interactive NetworkX graph built dynamically from stored memories, entities, sources, contexts, projects, and events.")

    col1, col2 = st.columns(2)
    with col1:
        node_types = st.multiselect(
            "Node Types",
            options=[n.value for n in GraphNodeType],
            default=[n.value for n in GraphNodeType],
        )
    with col2:
        edge_types = st.multiselect(
            "Relationship Types",
            options=[e.value for e in GraphEdgeType],
            default=[e.value for e in GraphEdgeType],
        )

    g_data = mesh.graph.to_serializable(
        allowed_node_types=set(node_types),
        allowed_edge_types=set(edge_types),
    )
    st.caption(f"Showing **{len(g_data['nodes'])}** nodes and **{len(g_data['edges'])}** relationships.")
    render_interactive_graph(g_data, height=580)


def render_timeline_explorer(mesh: MemoryMesh) -> None:
    st.header("Timeline Explorer (Bitemporal Evolution)")
    st.caption("Inspect valid time (`valid_from` -> `valid_to`) separately from transaction time (`recorded_at`, `superseded_at`).")

    subject_filter = st.text_input("Filter by Entity / Subject (optional)", placeholder="e.g., Server A")
    rows = mesh.timeline(subject=subject_filter or None)
    if not rows:
        st.info("No memories match the timeline filter.")
        return

    df = pd.DataFrame(rows)
    display_cols = [
        "memory_id", "subject", "attribute", "value", "status",
        "temporal_status", "valid_from", "valid_to", "recorded_at",
        "superseded_at", "superseded_by", "source_id", "confidence",
    ]
    st.dataframe(df[[c for c in display_cols if c in df.columns]], use_container_width=True, hide_index=True)

    st.subheader("Chronological Memory Evolution")
    for r in rows:
        badge = "🟢" if r["status"] == "active" else ("🟡" if r["status"] in ("contested", "pending_review") else "⚪")
        st.markdown(
            f"{badge} **{r['subject']}** `{r['attribute']}` = **{r['value']}** "
            f"(`{r['status']}` | context=`{r['context'] or 'global'}`)  \n"
            f"Valid: `{r['valid_from'] or 'unspecified'}` → `{r['valid_to'] or 'open/present'}` | "
            f"Recorded: `{r['recorded_at']}` | Superseded by: `{r['superseded_by'] or '—'}` | "
            f"Source: `{r['source_id']}` (conf={r['confidence']})"
        )


def render_semantic_search(mesh: MemoryMesh) -> None:
    st.header("Context-Aware Semantic Search")
    st.caption("Hybrid retrieval combining SentenceTransformers + FAISS, entity/attribute matching, bitemporal filters, and context scoping.")

    examples = [
        "What Python version does Server A currently use in production?",
        "What Python version did Server A use previously?",
        "What Python version is used in testing?",
        "Why was Server A Python version changed?",
        "Who provided the latest information about Server A?",
        "Which memories are contradictory?",
        "Which information is uncertain?",
        "What memories depend on PostgreSQL?",
    ]
    selected_ex = st.selectbox("Quick Sample Questions", options=["(custom)"] + examples)
    default_q = "" if selected_ex == "(custom)" else selected_ex

    query_text = st.text_input("Natural-Language Query", value=default_q, placeholder="Ask a question across time, context, provenance, or dependencies...")

    c1, c2, c3, c4 = st.columns(4)
    ctx_env = c1.text_input("Filter Context: Environment", placeholder="e.g., testing")
    ctx_proj = c2.text_input("Filter Context: Project", placeholder="e.g., project alpha")
    include_hist = c3.checkbox("Include Historical", value=False)
    use_as_of = c4.checkbox("Point-in-Time (as_of)", value=False)
    as_of_dt = None
    if use_as_of:
        as_of_date = st.date_input("As-of Date")
        as_of_dt = datetime.combine(as_of_date, time.max, tzinfo=timezone.utc)

    if st.button("Search MemoryMesh", type="primary") or selected_ex != "(custom)":
        if not query_text.strip():
            st.warning("Enter a query first.")
            return
        ctx_filter: dict[str, str] = {}
        if ctx_env.strip():
            ctx_filter["environment"] = ctx_env.strip()
        if ctx_proj.strip():
            ctx_filter["project"] = ctx_proj.strip()

        res = mesh.query(
            query_text=query_text,
            context=ctx_filter,
            as_of=as_of_dt,
            include_historical=include_hist,
            top_k=8,
        )

        st.subheader("Evidence-Backed Answer")
        st.success(res.answer)
        if res.uncertainty_note:
            st.warning(f"Uncertainty Notice: {res.uncertainty_note}")
        if res.conflict_warnings:
            for cw in res.conflict_warnings:
                st.error(cw)

        st.caption(f"Retrieved {len(res.hits)} hit(s) in {res.latency_ms:.2f} ms (as_of={res.as_of.isoformat()})")
        for hit in res.hits:
            m = hit.memory
            with st.expander(f"[{hit.score:.3f}] {m.content} ({m.status.value})", expanded=True):
                st.write(f"**Explanation:** {hit.explanation}")
                st.write(
                    f"**Provenance:** `{m.provenance.source_id}` ({m.provenance.source_type.value}) | "
                    f"**Confidence:** `{m.confidence:.2f}` | **Context:** `{m.context.label()}` | "
                    f"**Temporal:** `{hit.temporal_status.value}`"
                )
                if hit.superseded_by:
                    st.write(f"**Superseded By:** `{hit.superseded_by}`")
                if hit.dependents:
                    st.write(f"**Dependents:** {hit.dependents}")


def render_provenance_explorer(mesh: MemoryMesh) -> None:
    st.header("Provenance & Confidence Explorer")
    st.caption("Inspect original statements, source reliability, explicit vs inferred flags, and supporting/challenging evidence.")

    memories = mesh.db.list_memories()
    if not memories:
        st.info("No memories stored yet.")
        return

    for mem in memories:
        p = mem.provenance
        with st.expander(
            f"[{mem.status.value.upper()}] {mem.content} | conf={mem.confidence:.2f} | src={p.source_id}"
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Original Statement:**", p.original_statement)
                st.write(f"**Source ID:** `{p.source_id}` | **Type:** `{p.source_type.value}`")
                st.write(f"**Verification:** `{p.verification_status.value}` | **Inferred:** `{p.is_inferred}`")
                st.write(f"**Source Timestamp:** `{p.source_timestamp.isoformat() if p.source_timestamp else 'not provided'}`")
                st.write(f"**Recorded Timestamp:** `{p.recorded_timestamp.isoformat()}`")
            with c2:
                st.write("**Confidence Dimensions:**")
                st.json(mem.confidence_dimensions.model_dump(mode="json"))

            st.write(f"**Supporting Evidence ({len(p.supporting_evidence)}):**")
            for ev in p.supporting_evidence:
                st.write(f"- `{ev.source_id}` ({ev.source_type.value}, rel={ev.reliability:.2f}): {ev.statement}")

            if p.challenging_evidence:
                st.write(f"**Challenging Evidence ({len(p.challenging_evidence)}):**")
                for ev in p.challenging_evidence:
                    st.error(f"- `{ev.source_id}` ({ev.source_type.value}, rel={ev.reliability:.2f}): {ev.statement}")

            # Allow user to add corroboration interactively
            with st.form(key=f"corrob_{mem.id}"):
                new_src = st.text_input("Corroborating Source ID", placeholder="e.g., audit:ci_runner", key=f"csrc_{mem.id}")
                new_type = st.selectbox("Source Type", options=[s.value for s in SourceType], key=f"ctype_{mem.id}")
                if st.form_submit_button("Add Corroborating Evidence") and new_src.strip():
                    mesh.corroborate_memory(mem.id, new_src.strip(), SourceType(new_type))
                    st.rerun()


def render_evaluation_dashboard(mesh: MemoryMesh) -> None:
    st.header("Evaluation & Benchmark Dashboard")
    st.caption("Measures MemoryMesh against 57 realistic evaluation scenarios and compares with an Append-Only RAG baseline.")

    if st.button("Run Full 57-Scenario Benchmark Suite", type="primary"):
        with st.spinner("Running 57 evaluation scenarios + retrieval benchmark (isolated in-memory engine)..."):
            st.session_state["benchmark_report"] = run_benchmark()

    report = st.session_state.get("benchmark_report")
    if report is None:
        st.info("Click **Run Full 57-Scenario Benchmark Suite** to compute live metrics from actual backend execution.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision Accuracy", f"{report['decision_accuracy']*100:.1f}%")
    c2.metric("Macro F1", f"{report['macro_f1']*100:.1f}%")
    c3.metric("Contradiction F1", f"{report['contradiction_f1']*100:.1f}%")
    c4.metric("False Positive Conflict Rate", f"{report['false_positive_conflict_rate']*100:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Temporal Retrieval Acc", f"{report['temporal_retrieval_accuracy']*100:.1f}%")
    c6.metric("Context Retrieval Acc", f"{report['context_retrieval_accuracy']*100:.1f}%")
    c7.metric("Provenance Completeness", f"{report['provenance_completeness']*100:.1f}%")
    c8.metric("Mean / P95 Latency", f"{report['mean_latency_ms']} / {report['p95_latency_ms']} ms")

    st.subheader("MemoryMesh vs. Append-Only Memory Baseline")
    bc = report["baseline_comparison"]
    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Decision Accuracy",
                "Append-Only Baseline": f"{bc['baseline_decision_accuracy']*100:.1f}%",
                "MemoryMesh": f"{bc['memorymesh_decision_accuracy']*100:.1f}%",
            },
            {
                "Metric": "Temporal Retrieval Accuracy",
                "Append-Only Baseline": f"{bc['baseline_temporal_retrieval_accuracy']*100:.1f}%",
                "MemoryMesh": f"{bc['memorymesh_temporal_retrieval_accuracy']*100:.1f}%",
            },
            {
                "Metric": "Contradictions Detected",
                "Append-Only Baseline": bc["baseline_contradictions_detected"],
                "MemoryMesh": bc["memorymesh_contradictions_detected"],
            },
            {
                "Metric": "Stored / Active Memories",
                "Append-Only Baseline": f"{bc['baseline_stored_records']} (polluted)",
                "MemoryMesh": f"{bc['memorymesh_active_records']} active",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Per-Category Accuracy")
    cat_rows = [
        {
            "Category": k,
            "Correct": v["correct"],
            "Total": v["total"],
            "Accuracy": round(v["correct"] / v["total"], 3) if v["total"] else 0.0,
        }
        for k, v in report["per_category"].items()
    ]
    st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    with st.expander("Detailed Scenario Execution Log (57 Scenarios)", expanded=False):
        st.dataframe(pd.DataFrame(report["scenario_logs"]), use_container_width=True, hide_index=True)


def render_hackathon_demo(mesh: MemoryMesh) -> None:
    st.header("Hackathon Live Demonstration")
    st.caption("One-click execution of all 10 required scenarios directly through the live MemoryMesh SQLite + FAISS + NetworkX backend.")

    col1, col2 = st.columns([1, 1])
    if col1.button("Run Complete 10-Step Live Demo", type="primary"):
        with st.spinner("Executing 10-step scenario through MemoryMesh engine..."):
            st.session_state["demo_steps"] = run_hackathon_demo(mesh=mesh, reset_first=True)
            st.success("10-step live demonstration completed! Explore all tabs to inspect graph, conflicts, timeline, and retrieval.")
    if col2.button("Reset Demonstration Dataset"):
        mesh.reset()
        st.session_state.pop("demo_steps", None)
        st.session_state.pop("pending_decision", None)
        st.warning("MemoryMesh database and graph reset cleanly.")
        st.rerun()

    steps = st.session_state.get("demo_steps")
    if steps:
        for step in steps:
            with st.expander(f"Step {step.step_number}: {step.title} — [{step.category}]", expanded=True):
                st.write(f"**Input:** {step.input_summary}")
                st.write(f"**Outcome:** `{step.outcome}`")
                st.info(step.reasoning)
                if step.details:
                    st.json(step.details)


def render_delete_memory(mesh: MemoryMesh) -> None:
    """Safely soft-delete a selected memory while preserving its audit trail."""
    st.header("Memory Management")
    st.caption("Review saved memories and remove outdated or unwanted entries without permanently erasing their provenance.")

    all_memories = mesh.db.list_memories()
    available = [m for m in all_memories if m.status != MemoryStatus.DELETED]
    deleted = [m for m in all_memories if m.status == MemoryStatus.DELETED]

    if not available:
        st.info("There are no memories available to delete.")
    else:
        search = st.text_input(
            "Search memories",
            placeholder="Search by subject, value, content, or source…",
            key="delete_memory_search",
        ).strip().lower()
        filtered = [
            m for m in available
            if not search or search in " ".join([
                m.claim.subject, m.claim.attribute, m.claim.value,
                m.content, m.provenance.source_id,
            ]).lower()
        ]
        if not filtered:
            st.warning("No memories match that search.")
        else:
            by_id = {m.id: m for m in filtered}
            selected_id = st.selectbox(
                "Select a memory",
                options=list(by_id),
                format_func=lambda mid: f"{by_id[mid].claim.subject} · {by_id[mid].claim.attribute}: {by_id[mid].claim.value}  [{mid}]",
                key="delete_memory_selected",
            )
            selected = by_id[selected_id]
            with st.container(border=True):
                st.markdown(f"#### {selected.claim.subject}")
                st.write(selected.content)
                a, b, c = st.columns(3)
                a.metric("Status", selected.status.value.replace("_", " ").title())
                b.metric("Confidence", f"{selected.confidence:.0%}")
                c.metric("Source", selected.provenance.source_id)
                st.caption(f"Memory ID: {selected.id} · Context: {selected.context.label()}")
                st.warning("Soft deletion hides this memory from normal retrieval and the knowledge graph. Its database record, provenance, and audit trail are retained.")
            confirm = st.checkbox(
                "I understand this memory will be hidden from normal use.",
                key="delete_memory_confirm",
            )
            if st.button("Delete selected memory", type="primary", disabled=not confirm, key="delete_memory_action"):
                if mesh.delete_memory(selected_id):
                    st.success("Memory soft-deleted. Its history and provenance have been preserved.")
                    st.rerun()
                else:
                    st.error("This memory could not be deleted. It may already have been deleted.")

    with st.expander(f"Previously deleted memories ({len(deleted)})"):
        if not deleted:
            st.caption("No deleted memories.")
        else:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Memory ID": m.id,
                        "Subject": m.claim.subject,
                        "Attribute": m.claim.attribute,
                        "Value": m.claim.value,
                        "Deleted At": m.metadata.get("deleted_at", "Unknown"),
                        "Source": m.provenance.source_id,
                    }
                    for m in deleted
                ]),
                use_container_width=True,
                hide_index=True,
            )