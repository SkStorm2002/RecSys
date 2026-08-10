"""Backend selection — the one place the UI learns which service it is talking to.

Every other UI module imports `RecommenderService` (the Protocol) and never a
concrete class. This file is the single exception, and keeping it to one file is
what makes the swap at C11 a one-line change rather than a search-and-replace.

Selected by the `RECSYS_BACKEND` environment variable:

    stub    synthetic catalog — no artifacts, no GPU, instant   (the default)
    engine  the real v2 cascade                                 (arrives at C11)

The default is `stub` deliberately: an app that silently falls back to fake data
is bad, but an app that refuses to start because a 17 GB checkpoint is missing is
worse during development. The tradeoff is made safe by `health()` carrying a
warning that the UI is required to render.
"""

from __future__ import annotations

import os

from recsys.contracts import RecommenderService
from recsys.serving import StubService

DEFAULT_BACKEND = "stub"
ENV_VAR = "RECSYS_BACKEND"


def available_backends() -> dict[str, str]:
    """name -> one-line description, for the status page."""
    return {
        "stub": "synthetic catalog (StubService) — no artifacts required",
        "engine": "the trained v2 cascade — not built yet (C11)",
    }


def build_service(name: str | None = None) -> RecommenderService:
    """Construct the selected backend. Pure — no Streamlit, so tests can call it."""
    name = (name or os.environ.get(ENV_VAR) or DEFAULT_BACKEND).strip().lower()

    if name == "stub":
        return StubService()

    if name == "engine":
        raise NotImplementedError(
            "The real engine arrives at C11. Until then run with RECSYS_BACKEND=stub "
            "(the default). See docs/COMPONENT_MAP.md."
        )

    known = ", ".join(available_backends())
    raise ValueError(f"Unknown {ENV_VAR}={name!r}. Known backends: {known}.")


def get_service() -> RecommenderService:
    """The cached, app-facing accessor.

    `cache_resource` gives one instance per process rather than per rerun — the
    lifespan pattern. It matters far more once the backend loads a FAISS index
    and a quantized LLM; wiring it now means that change costs nothing later.
    """
    import streamlit as st

    @st.cache_resource(show_spinner="Loading the recommender…")
    def _build(name: str) -> RecommenderService:
        return build_service(name)

    return _build(os.environ.get(ENV_VAR, DEFAULT_BACKEND))
