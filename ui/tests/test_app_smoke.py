"""End-to-end boot test using Streamlit's own test harness.

The component tests cover the pure builders; this covers the wiring — that the
app actually starts, renders every tab, and does not raise. It is the only test
that exercises `st.navigation`, `cache_resource` and session state for real.

`AppTest` runs the script in-process with a simulated session, so it needs no
browser and no server. Slower than the pure tests (a couple of seconds), still
fast enough to stay in the smoke suite, where it belongs: a UI that does not boot
is not a lint error, it is a broken app.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

APP = Path(__file__).resolve().parents[2] / "ui" / "app.py"


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    return at


def test_the_app_boots_without_raising(app):
    assert not app.exception, [str(e) for e in app.exception]


def test_the_synthetic_warning_is_actually_rendered(app):
    """The stub's health() carries a warning saying nothing on screen is evidence.

    The serving suite asserts the warning EXISTS; this asserts the UI SHOWS it.
    Both ends are needed — a disclosure that is generated and never displayed is
    the same as no disclosure at all.
    """
    rendered = " ".join(m.value for m in app.markdown)
    assert "SYNTHETIC" in rendered


def test_the_sidebar_offers_library_controls(app):
    assert any("library" in m.value.lower() for m in app.sidebar.markdown)
    assert app.sidebar.slider, "results-per-lane control is missing"


def test_all_lanes_render_side_by_side(app):
    """The three-lane comparison is the product screen and the results table."""
    from recsys.contracts import LaneId

    rendered = " ".join(m.value for m in app.markdown)
    for lane in (LaneId.SID_LLM, LaneId.SASREC, LaneId.POPULARITY):
        assert lane.label in rendered, f"{lane.label} did not render"


def test_the_app_starts_with_an_empty_library(app):
    """The state every real user begins in, and the whole of claim C4.

    An earlier version seeded a library unconditionally so the preview looked
    fuller, which made the empty state the one thing the page could not show.
    """
    assert app.session_state["library"] == []


def test_conditioned_lanes_explain_themselves_when_there_is_no_history(app):
    """SID-LLM and SASRec have nothing to condition on, so they must say so —
    not render as empty columns, which reads as 'the model found nothing'."""
    rendered = " ".join(m.value for m in app.markdown)
    assert "no history to condition on" in rendered


def test_evidence_chips_reach_the_page(app):
    rendered = " ".join(m.value for m in app.markdown)
    assert "rs-chip" in rendered


def test_switching_tabs_does_not_raise(app):
    """Every tab renders on first run; a failure in any of them shows up here."""
    assert not app.exception
    assert len(app.tabs) >= 4, f"expected the four preview tabs, got {len(app.tabs)}"
