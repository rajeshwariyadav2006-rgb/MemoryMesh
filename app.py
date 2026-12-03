"""Streamlit entrypoint for MemoryMesh: Conflict-Aware Long-Term AI Memory."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure local `src/` is importable even if launched directly via `streamlit run app.py`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

from memorymesh.config import MemoryMeshConfig
from memorymesh.engine import MemoryMesh
from memorymesh.ui.components import inject_custom_css
from memorymesh.ui.views import (
    render_add_memory,
    render_conflict_center,
    render_decision_intelligence,
    render_delete_memory,
    render_evaluation_dashboard,
    render_hackathon_demo,
    render_memory_graph,
    render_overview,
    render_provenance_explorer,
    render_semantic_search,
    render_timeline_explorer,
)

st.set_page_config(
    page_title="MemoryMesh — Intelligent Memory Platform",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_memorymesh() -> MemoryMesh:
    """Create and cache a persistent MemoryMesh instance across Streamlit reruns."""
    return MemoryMesh(MemoryMeshConfig())


def main() -> None:
    inject_custom_css()
    mesh = get_memorymesh()

    with st.sidebar:
        st.title("◈ MemoryMesh")
        st.caption("INTELLIGENT MEMORY PLATFORM")
        page = st.radio(
            "Navigation",
            options=[
                "Overview Dashboard",
                "Hackathon Demo",
                "Add Memory",
                "Delete Memory",
                "Decision Intelligence",
                "Conflict Center",
                "Memory Graph",
                "Timeline Explorer",
                "Semantic Search",
                "Provenance Explorer",
                "Evaluation Dashboard",
            ],
        )
        st.divider()
        s = mesh.stats()
        st.metric("Active / Total", f"{s['active_memories']} / {s['total_memories']}")
        st.metric("Unresolved Conflicts", s["unresolved_conflicts"])
        st.metric("Pending Reviews", s["pending_reviews"])

    dispatch = {
        "Overview Dashboard": render_overview,
        "Hackathon Demo": render_hackathon_demo,
        "Add Memory": render_add_memory,
        "Delete Memory": render_delete_memory,
        "Decision Intelligence": render_decision_intelligence,
        "Conflict Center": render_conflict_center,
        "Memory Graph": render_memory_graph,
        "Timeline Explorer": render_timeline_explorer,
        "Semantic Search": render_semantic_search,
        "Provenance Explorer": render_provenance_explorer,
        "Evaluation Dashboard": render_evaluation_dashboard,
    }
    dispatch[page](mesh)


if __name__ == "__main__":
    main()
