"""Evidence chips — the audit trail, rendered.

Spec §6 rule 3: *the evidence chips render under the card. A user can audit the
reason.* This module is that rule's implementation.

The chips are not decoration and not derived from the card's text. They come
straight from `EvidencePayload.chips()`, which is built from the same payload the
explainer was given. So a chip cannot disagree with the explanation above it —
they are two renderings of one set of facts.

`prefix` and `library` are the two that matter. Together they say *"this shares
two semantic-ID codes with Hollow Knight, which is in your library"* — the
structural, checkable claim that an item-ID model cannot make at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from recsys.contracts import RecItem
from ui.components.html import esc, truncate

#: chip kind -> (css modifier, leading glyph, character budget)
KIND_STYLE: dict[str, tuple[str, str, int]] = {
    "genre": ("genre", "", 22),
    "platform": ("platform", "", 16),
    "sid": ("sid", "", 24),
    "prefix": ("prefix", "⋔", 26),
    "library": ("library", "▸", 30),
    "rag": ("rag", "❝", 26),
}

#: Render order, so a row of chips reads the same way on every card regardless of
#: what order the payload happened to produce them in.
KIND_ORDER = ("prefix", "library", "genre", "platform", "rag", "sid")


def chip_html(kind: str, text: str) -> str:
    """One chip. Unknown kinds degrade to the neutral style rather than vanish."""
    modifier, glyph, budget = KIND_STYLE.get(kind, ("", "", 24))
    cls = f"rs-chip rs-chip-{modifier}" if modifier else "rs-chip"
    lead = f"<span>{esc(glyph)}</span>" if glyph else ""
    return f'<span class="{cls}" title="{esc(text)}">{lead}{esc(truncate(text, budget))}</span>'


def sort_chips(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Stable sort into `KIND_ORDER`; unknown kinds go last, order preserved."""
    ordered = list(pairs)
    return sorted(
        ordered,
        key=lambda p: KIND_ORDER.index(p[0]) if p[0] in KIND_ORDER else len(KIND_ORDER),
    )


def chips_html(pairs: Iterable[tuple[str, str]], limit: int = 6) -> str:
    """A chip row. `limit` caps the visible count and adds a `+N` overflow chip."""
    ordered = sort_chips(pairs)
    if not ordered:
        return ""
    shown, hidden = ordered[:limit], len(ordered) - limit
    out = "".join(chip_html(k, v) for k, v in shown)
    if hidden > 0:
        out += f'<span class="rs-chip">+{hidden}</span>'
    return f'<div class="rs-chips">{out}</div>'


def item_chips(item: RecItem) -> list[tuple[str, str]]:
    """Chips for one item.

    Prefers the evidence payload — that is the audited source. Falls back to the
    item's own fields only when there is no payload (browse grids, title search),
    where there is no recommendation to justify and so nothing to audit.
    """
    if item.evidence is not None:
        return list(item.evidence.chips())
    out: list[tuple[str, str]] = []
    if item.genre:
        out.append(("genre", item.genre))
    if item.platform:
        out.append(("platform", item.platform))
    if item.sid_text:
        out.append(("sid", item.sid_text))
    return out


def render(pairs: Sequence[tuple[str, str]], limit: int = 6) -> None:
    import streamlit as st

    st.markdown(chips_html(pairs, limit), unsafe_allow_html=True)
