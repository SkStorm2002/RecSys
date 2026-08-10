"""Banners, stat strips, and the backend-health disclosure.

`backend_banner()` is the one function here with a real obligation behind it. The
stub returns a warning saying its catalog is generated and nothing on screen is
evidence for any claim; this renders it, unmissably, at the top of every page.

That is not politeness. The stub is the only backend until C11, which is a long
stretch of the project during which a screenshot could be mistaken for a result.
The warning is asserted by a test in the serving suite and rendered by a test
here, so removing either end fails CI.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from recsys.contracts import LaneId, RecResponse, ServiceHealth
from ui.components.html import esc

# ---------------------------------------------------------------------------
# Banners
# ---------------------------------------------------------------------------


def banner_html(text: str, kind: str = "info") -> str:
    kind = kind if kind in ("info", "warn", "bad") else "info"
    return f'<div class="rs-banner rs-banner-{kind}">{text}</div>'


def banner(text: str, kind: str = "info") -> None:
    import streamlit as st

    st.markdown(banner_html(text, kind), unsafe_allow_html=True)


def backend_banner_html(health: ServiceHealth) -> str:
    """The synthetic/degraded disclosure. Returns '' when there is nothing to say."""
    if not health.warnings:
        return ""
    lead = f"<b>{esc(health.backend)}</b> · {esc(health.dataset)}"
    body = "<br>".join(esc(w) for w in health.warnings)
    return banner_html(f"{lead}<br>{body}", "warn")


def backend_banner(health: ServiceHealth) -> None:
    import streamlit as st

    markup = backend_banner_html(health)
    if markup:
        st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Stat strips
# ---------------------------------------------------------------------------


def stat_strip_html(pairs: Iterable[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div class="rs-stat"><div class="rs-stat-k">{esc(k)}</div>'
        f'<div class="rs-stat-v">{v}</div></div>'
        for k, v in pairs
    )
    return f'<div class="rs-stats">{cells}</div>' if cells else ""


def stat_strip(pairs: Sequence[tuple[str, str]]) -> None:
    import streamlit as st

    st.markdown(stat_strip_html(pairs), unsafe_allow_html=True)


def response_stats(response: RecResponse) -> list[tuple[str, str]]:
    """What one recommendation actually cost.

    `candidates_considered` is shown per lane rather than once, because it means
    different things per lane on purpose: the catalog size for a model that
    scores everything, the beam width for one that enumerates nothing. That gap
    is claim C2, so the UI shows it instead of averaging it away.
    """
    out: list[tuple[str, str]] = [
        ("candidates", f"{response.candidates_considered:,}"),
        ("retrieval", f"{response.retrieval_ms:.0f}<small> ms</small>"),
    ]
    for lane in response.available_lanes:
        out.append((lane.lane.label.split(" (")[0], f"{lane.latency_ms:.0f}<small> ms</small>"))
    out.append(("total", f"{response.total_ms:.0f}<small> ms</small>"))
    return out


def accept_rate_stats(rates: dict[LaneId, tuple[int, int]]) -> list[tuple[str, str]]:
    """Live per-lane accept rate — spec §7's 'a visible number beats a paragraph'."""
    out: list[tuple[str, str]] = []
    for lane, (accepts, rated) in rates.items():
        pct = f"{accepts / rated:.0%}" if rated else "—"
        out.append((lane.label.split(" (")[0], f"{pct}<small> {accepts}/{rated}</small>"))
    return out


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def brand(title: str, subtitle: str = "") -> None:
    import streamlit as st

    sub = f'<div class="rs-brand-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="rs-brand">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def eyebrow(text: str) -> None:
    import streamlit as st

    st.markdown(f'<div class="rs-eyebrow">{esc(text)}</div>', unsafe_allow_html=True)


def health_table(health: ServiceHealth) -> dict[str, object]:
    """Flat dict for `st.json` on the status page — and for a provenance dump."""
    return {
        "backend": health.backend,
        "dataset": str(health.dataset),
        "catalog_size": health.catalog_size,
        "device": health.device,
        "lanes": {str(k): v for k, v in health.lanes.items()},
        "artifacts": [
            {"name": a.name, "path": a.path, "exists": a.exists, "detail": a.detail}
            for a in health.artifacts
        ],
        "config_hash": health.config_hash or "(unset — lands with C3)",
        "git_sha": health.git_sha or "(unset — lands with C3)",
        "warnings": list(health.warnings),
    }
