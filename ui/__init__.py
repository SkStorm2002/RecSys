"""Streamlit UI.

    app.py         entry point — page config, theme, navigation table
    theme.py       design tokens + the single CSS injection point
    shell.py       sidebar and page chrome
    state.py       typed wrapper over st.session_state
    backend.py     the ONLY module that names a concrete RecommenderService
    components/    reusable fragments, each split pure-builder / render-wrapper
    pages/         one module per route

Everything except `backend.py` imports the `RecommenderService` Protocol and
never a concrete implementation, which is what lets the whole UI be built and
tested before any model exists.
"""

from __future__ import annotations

__all__ = ["backend", "shell", "state", "theme"]
