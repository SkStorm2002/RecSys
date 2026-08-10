"""Page chrome: the sidebar and the standard page header.

Kept out of `app.py` so the entry point stays readable as a routing table rather
than becoming the place where everything meets — which is what happened to v1's
`main.py` at 427 lines.
"""

from __future__ import annotations

from recsys.contracts import RecommenderService, ServiceHealth
from ui.components import panels
from ui.state import AppState


def page_header(title: str, subtitle: str = "", *, health: ServiceHealth | None = None) -> None:
    """Brand block plus the backend disclosure. Every page starts with this."""
    import streamlit as st

    panels.brand(title, subtitle)
    if health is not None:
        panels.backend_banner(health)
    st.divider()


def sidebar(service: RecommenderService, state: AppState) -> None:
    """Library management and session controls.

    The library lives in the sidebar rather than on a page because it is context
    for everything: the recommendations, the chat, and the evidence all condition
    on it, so it needs to stay visible while the user moves between pages.
    """
    import streamlit as st

    with st.sidebar:
        st.markdown("### 🎮 Your library")
        library = state.library

        if not library:
            st.caption(
                "Empty. Every lane except the popularity floor needs at least one "
                "game to condition on."
            )
        for idx in library:
            item = service.item(idx)
            col_title, col_remove = st.columns([5, 1])
            col_title.caption(item.title[:34])
            if col_remove.button("✕", key=f"lib-rm-{idx}", help="Remove"):
                state.remove_from_library(idx)
                st.rerun()

        st.divider()
        st.markdown("### ➕ Add by name")
        query = st.text_input(
            "Search titles",
            placeholder="crimson, hollow, verdant…",
            label_visibility="collapsed",
        )
        if query:
            hits = service.search_titles(query, limit=8)
            if not hits:
                st.caption("No titles match.")
            for item in hits:
                if st.button(
                    f"＋ {item.title[:28]}",
                    key=f"lib-add-{item.idx}",
                    use_container_width=True,
                ):
                    state.add_to_library(item.idx)
                    st.rerun()

        st.divider()
        state.top_k = st.slider("Results per lane", 5, 20, state.top_k)

        if st.button("♻️ Reset session", use_container_width=True):
            state.reset()
            st.rerun()

        rates = state.accept_rates()
        if rates:
            st.divider()
            st.markdown("### 📈 This session")
            panels.stat_strip(panels.accept_rate_stats(rates))
