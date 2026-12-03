"""Smoke tests verifying all Streamlit dashboard views render without exceptions."""

from __future__ import annotations

import streamlit as st
from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_all_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORYMESH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORYMESH_DB_PATH", str(tmp_path / "ui_test.db"))
    monkeypatch.setenv("MEMORYMESH_USE_OLLAMA", "false")
    st.cache_resource.clear()

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception

    # Navigate to Hackathon Demo and click Run Complete 10-Step Live Demo
    at.sidebar.radio[0].set_value("Hackathon Demo").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    # Cycle through every dashboard page with live demo data populated
    pages = [
        "Overview Dashboard",
        "Add Memory",
        "Delete Memory",
        "Decision Intelligence",
        "Conflict Center",
        "Memory Graph",
        "Timeline Explorer",
        "Semantic Search",
        "Provenance Explorer",
        "Evaluation Dashboard",
    ]
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"
