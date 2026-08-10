"""Entry point.

    streamlit run ui/app.py            # uses RECSYS_BACKEND, defaults to stub
    RECSYS_BACKEND=stub streamlit run ui/app.py

Deliberately thin: page config, theme, the navigation table, the sidebar. All
rendering lives in `ui/pages/`, all logic behind `RecommenderService`. v1's
equivalent grew to 427 lines because it was where routing, layout, state and
model calls all met; keeping this file to a routing table is how that is avoided.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Support `streamlit run ui/app.py` from the repo root without an editable
# install — Streamlit puts the script's own directory on sys.path, not the root.
_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

from ui import shell, theme
from ui.backend import get_service
from ui.pages import preview
from ui.state import AppState


def main() -> None:
    st.set_page_config(
        page_title="Semantic-ID Recommender",
        page_icon="🎮",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    theme.inject()

    service = get_service()
    state = AppState.bind()

    # C2 adds the product pages here; nothing else in the file changes.
    pages = [
        st.Page(preview.render, title="Preview", icon="🧩", url_path="preview", default=True),
    ]

    nav = st.navigation(pages)
    shell.sidebar(service, state)
    nav.run()


if __name__ == "__main__":
    main()
