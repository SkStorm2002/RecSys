"""The game card — the atom the whole product is built from.

One card carries four things, in decreasing order of how loudly it shouts:

    rank + title      what to play
    evidence chips    the checkable facts behind it        (spec §6 R3)
    the "why"         the explanation generated from them  (spec §6 R1/R2)
    day-zero badge    injected after training, zero interactions (claim C3)

Two decisions worth naming.

**Lane colour is carried by the card, not the column.** A card's left border and
rank badge take the accent of the lane that surfaced it, via a per-instance CSS
variable. So a card stays legible when it is lifted out of its column — into a
"why" drawer, a chat reply, or a saved-list — which is where lane identity is
most easily lost and most needed.

**An unpersonalised "why" is styled differently, not hidden.** When the evidence
has no library driver (the popularity floor, or a cold-start user), the card says
so in muted italics rather than dressing a generic sentence up as a personal one.
Making that visually distinct is the UI half of the honesty the evidence contract
enforces in the data.
"""

from __future__ import annotations

from recsys.contracts import LaneId, RecItem
from ui.components.chips import chips_html, item_chips
from ui.components.html import esc, style_attr, truncate
from ui.theme import lane_var

TITLE_LIMIT = 68


def card_html(
    item: RecItem,
    *,
    lane: LaneId | None = None,
    show_rank: bool = True,
    show_why: bool = True,
    show_score: bool = False,
    chip_limit: int = 6,
) -> str:
    """Build one card's markup. Pure — no Streamlit, fully unit-testable."""
    accent = lane_var(lane) if lane is not None else None
    accent_style = style_attr(**{"--rs-lane-accent": accent}) if accent else ""

    rank = f'<span class="rs-rank">{esc(item.rank)}</span>' if show_rank and item.rank else ""
    badge = '<span class="rs-dayzero">DAY-ZERO</span>' if item.is_day_zero else ""
    score = f'<span class="rs-score">{item.score:.3f}</span>' if show_score and item.score else ""

    why = ""
    if show_why and item.why:
        personal = item.evidence is not None and item.evidence.is_personalized
        cls = "rs-why" if personal else "rs-why rs-why-generic"
        why = f'<div class="{cls}">{esc(item.why)}</div>'

    return (
        f'<div class="rs-card"{accent_style}>'
        f'<div class="rs-card-head">{rank}'
        f'<span class="rs-title">{esc(truncate(item.title, TITLE_LIMIT))}{badge}</span>'
        f"{score}</div>"
        f"{chips_html(item_chips(item), chip_limit)}"
        f"{why}"
        f"</div>"
    )


def render(
    item: RecItem,
    *,
    lane: LaneId | None = None,
    show_rank: bool = True,
    show_why: bool = True,
    show_score: bool = False,
    chip_limit: int = 6,
) -> None:
    import streamlit as st

    st.markdown(
        card_html(
            item,
            lane=lane,
            show_rank=show_rank,
            show_why=show_why,
            show_score=show_score,
            chip_limit=chip_limit,
        ),
        unsafe_allow_html=True,
    )
