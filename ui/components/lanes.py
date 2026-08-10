"""Lane columns and the side-by-side comparison.

The product screen and the results table in spec §11 are the *same* comparison:
SID-LLM (primary) against item-ID SASRec (baseline) against popularity (floor),
on identical inputs. This module renders that comparison.

It also computes **lane disagreement**, which is the part a plain three-column
layout misses. If all three lanes return the same ten games, the comparison looks
impressive and means nothing. Marking the items only one lane found turns the
screen from a layout into an observation — and the same numbers feed the research
console later, so what the demo shows and what the writeup reports come from one
function.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

from recsys.contracts import LaneId, LaneResult, RecItem, RecResponse, Verdict
from ui.components import cards
from ui.components.html import esc
from ui.theme import lane_glyph, lane_var

FeedbackFn = Callable[[LaneId, RecItem, Verdict], None]


# ---------------------------------------------------------------------------
# Disagreement analysis — pure, and shared with the research console
# ---------------------------------------------------------------------------


def item_lane_map(response: RecResponse) -> dict[str, frozenset[LaneId]]:
    """item_id -> the set of lanes that returned it."""
    acc: dict[str, set[LaneId]] = {}
    for lane in response.available_lanes:
        for item in lane.items:
            acc.setdefault(item.item_id, set()).add(lane.lane)
    return {k: frozenset(v) for k, v in acc.items()}


def exclusive_items(response: RecResponse) -> dict[LaneId, set[str]]:
    """lane -> item_ids that ONLY this lane surfaced.

    The interesting column of the comparison. A lane with no exclusives is
    contributing nothing the others do not already say.
    """
    owners = item_lane_map(response)
    out: dict[LaneId, set[str]] = {ln.lane: set() for ln in response.available_lanes}
    for item_id, lanes in owners.items():
        if len(lanes) == 1:
            out[next(iter(lanes))].add(item_id)
    return out


def pairwise_overlap(response: RecResponse) -> dict[tuple[LaneId, LaneId], float]:
    """Jaccard similarity between each pair of lanes' top-K sets.

    1.0 means two lanes returned identical sets — worth surfacing loudly, since
    it usually means one of them is not conditioning on what it should be.
    """
    lanes = response.available_lanes
    out: dict[tuple[LaneId, LaneId], float] = {}
    for a, b in combinations(lanes, 2):
        sa = {i.item_id for i in a.items}
        sb = {i.item_id for i in b.items}
        union = sa | sb
        out[(a.lane, b.lane)] = len(sa & sb) / len(union) if union else 0.0
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def lane_header_html(lane: LaneResult, n_exclusive: int | None = None) -> str:
    lid = lane.lane
    stat = ""
    if lane.available:
        bits = [f"{len(lane.items)} shown", f"{lane.latency_ms:.0f} ms"]
        if n_exclusive is not None:
            bits.append(f"{n_exclusive} only here")
        stat = f'<div class="rs-lane-stat">{esc(" · ".join(bits))}</div>'
    return (
        f'<div class="rs-lane" style="--rs-lane-accent:{lane_var(lid)}">'
        f'<div class="rs-lane-name">'
        f'<span class="rs-lane-glyph">{esc(lane_glyph(lid))}</span>{esc(lid.label)}</div>'
        f'<div class="rs-lane-sub">{esc(lid.blurb)}</div>'
        f"{stat}</div>"
    )


def render_lane(
    lane: LaneResult,
    *,
    key_prefix: str,
    on_feedback: FeedbackFn | None = None,
    exclusive: set[str] | None = None,
    show_score: bool = False,
) -> None:
    """One lane column: header, then its cards, optionally with 👍/👎."""
    import streamlit as st

    st.markdown(
        lane_header_html(lane, len(exclusive) if exclusive is not None else None),
        unsafe_allow_html=True,
    )

    if not lane.available:
        st.markdown(
            f'<div class="rs-lane-empty">{esc(lane.unavailable_reason)}</div>',
            unsafe_allow_html=True,
        )
        return

    if not lane.items:
        st.markdown('<div class="rs-lane-empty">No results.</div>', unsafe_allow_html=True)
        return

    for item in lane.items:
        cards.render(item, lane=lane.lane, show_score=show_score)
        if on_feedback is None:
            continue
        c1, c2, _ = st.columns([1, 1, 3])
        base = f"{key_prefix}-{lane.lane}-{item.idx}"
        if c1.button("👍", key=f"{base}-up", help="Accept — adds to your library"):
            on_feedback(lane.lane, item, Verdict.ACCEPT)
        if c2.button("👎", key=f"{base}-down", help="Reject"):
            on_feedback(lane.lane, item, Verdict.REJECT)


def render_comparison(
    response: RecResponse,
    *,
    key_prefix: str = "cmp",
    on_feedback: FeedbackFn | None = None,
    only: list[LaneId] | None = None,
    show_score: bool = False,
) -> None:
    """All lanes side by side, with disagreement marked."""
    import streamlit as st

    lanes = [ln for ln in response.lanes if only is None or ln.lane in only]
    if not lanes:
        st.info("No lanes to show.")
        return

    exclusives = exclusive_items(response)
    for col, lane in zip(st.columns(len(lanes)), lanes, strict=True):
        with col:
            render_lane(
                lane,
                key_prefix=key_prefix,
                on_feedback=on_feedback,
                exclusive=exclusives.get(lane.lane, set()),
                show_score=show_score,
            )
