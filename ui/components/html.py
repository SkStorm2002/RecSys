"""HTML primitives shared by every component.

Streamlit's `unsafe_allow_html` is the only way to get a design system with this
level of control, and it means **every string that came from data must be
escaped**. Game titles are user-facing catalog text: they contain `&`, and on
Amazon they contain things like `<b>` from scraped descriptions. One unescaped
title is a broken layout at best.

So the rule here is: components build HTML through `esc()` and never by direct
interpolation, and the pure `*_html()` builders are unit-tested for it.
"""

from __future__ import annotations

import html as _html


def esc(text: object) -> str:
    """Escape anything for safe interpolation into markup, quotes included."""
    return _html.escape(str(text), quote=True)


def truncate(text: str, limit: int) -> str:
    """Shorten to `limit` characters, with an ellipsis if it was cut.

    Applied BEFORE escaping so the limit counts visible characters rather than
    entity length — `&amp;` is one character to a reader and five to `len()`.
    """
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def style_attr(**props: str | None) -> str:
    """Build a `style="..."` attribute, dropping empty values.

    Used for per-instance values that cannot live in the stylesheet — chiefly
    `--rs-lane-accent`, which carries lane identity down into a card.
    """
    parts = [f"{k.replace('_', '-')}:{v}" for k, v in props.items() if v]
    return f' style="{esc("; ".join(parts))}"' if parts else ""
