"""C1 preview — every component exercised against the live backend.

This is not a product page. It exists so the design system can be seen working
end to end before the real pages are written at C2, and so a regression in any
component is visible on one screen.

It will be deleted, or demoted to a developer-only route, once C2 lands.
"""

from __future__ import annotations

import streamlit as st

from recsys.contracts import Flow, LaneId, RecItem, RecommenderService, Verdict
from ui.backend import get_service
from ui.components import cards, chips, lanes, panels
from ui.shell import page_header
from ui.state import AppState, feedback_event


def render() -> None:
    service = get_service()
    state = AppState.bind()

    page_header(
        "Semantic-ID Recommender",
        f"{service.health().catalog_size:,} items · component preview (C1)",
        health=service.health(),
    )

    _library_controls(service, state)

    tab_lanes, tab_cold, tab_atoms, tab_health = st.tabs(
        ["Lane comparison", "Cold start", "Component atoms", "Backend"]
    )

    with tab_lanes:
        _lane_comparison(service, state)
    with tab_cold:
        _cold_start(service, state)
    with tab_atoms:
        _atoms(service, state)
    with tab_health:
        _health(service)


# ---------------------------------------------------------------------------


def _library_controls(service: RecommenderService, state: AppState) -> None:
    """Seed or clear the library, one click apart.

    Seeding used to be unconditional, which made the empty state — the state every
    real new user is in, and the whole of claim C4 — the one thing this page could
    not show. Both states are now reachable, because an empty library is a first-
    class case here, not an edge case.
    """
    left, right = st.columns([3, 2])
    with left:
        if state.has_library:
            st.caption(f"Library: {len(state.library)} games. Conditioned lanes are live.")
        else:
            st.caption(
                "Library empty — the state a new user starts in. Lanes that need history "
                "report why they are unavailable; cold start still works."
            )
    with right:
        c1, c2 = st.columns(2)
        if c1.button("Seed library", use_container_width=True, disabled=state.has_library):
            genre = service.facets().genres[0]
            for item in service.browse(genres=[genre], limit=3):
                state.add_to_library(item.idx)
            st.rerun()
        if c2.button("Empty it", use_container_width=True, disabled=not state.has_library):
            state.clear_library()
            st.rerun()


def _lane_comparison(service: RecommenderService, state: AppState) -> None:
    st.caption(
        "The same comparison the results table reports: SID-LLM against the baseline "
        "against the floor, on identical input. Each header shows how many items only "
        "that lane surfaced — a lane with none is contributing nothing the others don't."
    )

    if state.last_response is None:
        state.last_response = service.sequential(state.library, k=state.top_k)
    response = state.last_response

    panels.stat_strip(panels.response_stats(response))
    st.caption(f"candidate source: *{response.source}*")

    overlap = lanes.pairwise_overlap(response)
    identical = [pair for pair, jac in overlap.items() if jac >= 0.999]
    if identical:
        pairs = ", ".join(f"{a.label} ≡ {b.label}" for a, b in identical)
        panels.banner(
            f"Two lanes returned <b>identical</b> sets: {pairs}. That usually means one "
            "is not conditioning on what it should be.",
            "bad",
        )

    def on_feedback(lane: LaneId, item: RecItem, verdict: Verdict) -> None:
        event = feedback_event(lane, item, verdict, Flow.SEQUENTIAL)
        state.record_feedback(event)
        service.log_feedback(event)
        if verdict == Verdict.ACCEPT:
            state.add_to_library(item.idx)
        st.rerun()

    lanes.render_comparison(response, key_prefix="prev", on_feedback=on_feedback, show_score=True)


def _cold_start(service: RecommenderService, state: AppState) -> None:
    facets = service.facets()
    st.caption(
        f"No history — genre facets only. Pick up to {facets.max_genre_picks} "
        f"({'native' if facets.genres_are_native else 'inferred'} genres)."
    )
    picked = st.multiselect(
        "Genres", list(facets.genres), default=state.genres or list(facets.genres[:2])
    )
    # The cap is enforced in state, not by the widget: `Facets.max_genre_picks` is
    # the backend's authority and a multiselect cannot express "at most N".
    picked = state.set_genres(picked, facets.max_genre_picks)
    if not picked:
        st.info("Choose at least one genre.")
        return

    response = service.cold_start(picked, k=state.top_k)
    panels.stat_strip(panels.response_stats(response))
    lanes.render_comparison(response, key_prefix="cold")


def _atoms(service: RecommenderService, state: AppState) -> None:
    """Each component on its own, so a visual regression is attributable."""
    response = service.sequential(state.library, k=3)

    panels.eyebrow("card · personalised")
    sid_lane = response.lane(LaneId.SID_LLM)
    if sid_lane is not None and sid_lane.items:
        item = sid_lane.items[0]
        cards.render(item, lane=LaneId.SID_LLM, show_score=True)
    else:
        item = None
        st.caption("Needs a library — seed one above to see a grounded card.")

    panels.eyebrow("card · unpersonalised (the floor names no driver)")
    floor = response.lane(LaneId.POPULARITY)
    if floor and floor.items:
        cards.render(floor.items[0], lane=LaneId.POPULARITY, show_score=True)

    panels.eyebrow("card · day-zero item, injected after training")
    # Ingestion mutates the catalog, and Streamlit reruns this function on every
    # interaction — so do it once per session rather than growing the catalog by
    # one game per click.
    if "_preview_day_zero" not in st.session_state:
        st.session_state["_preview_day_zero"] = service.ingest_live_item("Hollow Knight: Silksong")
    cards.render(st.session_state["_preview_day_zero"], lane=LaneId.SID_LLM, show_rank=False)

    panels.eyebrow("chips · every kind")
    chips.render(
        [
            ("prefix", "L2 match · 12·45"),
            ("library", "Crimson Vale"),
            ("genre", "Metroidvania"),
            ("platform", "PC"),
            ("rag", "Steam reviews"),
            ("sid", "12·45·200·1"),
        ]
    )

    panels.eyebrow("banners")
    panels.banner("Neutral information.", "info")
    panels.banner("Something needs attention.", "warn")
    panels.banner("Something is wrong.", "bad")

    panels.eyebrow("evidence payload · the admissible facts (spec §6 R1)")
    if item is not None and item.evidence is not None:
        st.json(item.evidence.claim_surface(), expanded=False)
        st.caption(
            "Any claim in the explanation above that is not entailed by one of these "
            "values is a hallucination by definition. That is what makes faithfulness "
            "measurable rather than a judgement call."
        )


def _health(service: RecommenderService) -> None:
    from ui.backend import ENV_VAR, available_backends

    health = service.health()
    st.markdown(f"**Active backend:** `{health.backend}`")
    st.caption(f"Select with the `{ENV_VAR}` environment variable.")
    for name, blurb in available_backends().items():
        st.markdown(f"- `{name}` — {blurb}")
    st.divider()
    st.json(panels.health_table(health), expanded=True)
