"""Smoke tests for the pure markup builders.

Every component splits into a pure `*_html()` function and a thin Streamlit
wrapper. All the logic lives in the pure half — escaping, truncation, ordering,
chip selection, lane disagreement — so it can be tested here without a browser,
an app context, or a screenshot.

The escaping tests are the load-bearing ones. `unsafe_allow_html` is how this UI
gets a design system, and catalog titles are untrusted text: real Amazon titles
contain `&`, and scraped descriptions contain raw tags.
"""

from __future__ import annotations

import pytest

from recsys.contracts import (
    CandidateFacts,
    Dataset,
    EvidencePayload,
    Explanation,
    Flow,
    LaneId,
    LaneResult,
    LaneSignal,
    LibraryEntry,
    RecItem,
    RecResponse,
    SidRelationship,
)
from ui.components import chips
from ui.components.cards import card_html
from ui.components.chips import chip_html, chips_html, item_chips, sort_chips
from ui.components.html import esc, style_attr, truncate
from ui.components.lanes import (
    exclusive_items,
    item_lane_map,
    lane_header_html,
    pairwise_overlap,
)
from ui.components.panels import (
    accept_rate_stats,
    backend_banner_html,
    banner_html,
    response_stats,
    stat_strip_html,
)
from ui.theme import lane_glyph, lane_var

pytestmark = pytest.mark.smoke


# --- fixtures ---------------------------------------------------------------


def _payload(personalized: bool = True) -> EvidencePayload:
    rel = (
        SidRelationship(
            candidate_sid=(12, 45, 200, 1),
            shared_prefix_depth=2,
            matched_library_titles=("Hollow Knight",),
            cluster_summary="hand-drawn 2D explorers",
            cluster_size=37,
        )
        if personalized
        else SidRelationship(candidate_sid=(12, 45, 200, 1))
    )
    return EvidencePayload(
        candidate=CandidateFacts("B99", "Blasphemous", "Metroidvania", "PC", "A punishing…"),
        lane_signal=LaneSignal(LaneId.SID_LLM, rank=1, score=0.83),
        user_library=(LibraryEntry("B01", "Hollow Knight", "Metroidvania", "PC"),),
        sid_relationship=rel,
    )


def _item(title: str = "Blasphemous", **kw) -> RecItem:
    payload = kw.pop("evidence", _payload())
    return RecItem(
        idx=kw.pop("idx", 7),
        item_id=kw.pop("item_id", "B99"),
        title=title,
        rank=kw.pop("rank", 1),
        score=kw.pop("score", 0.83),
        sid=(12, 45, 200, 1),
        genre="Metroidvania",
        platform="PC",
        evidence=payload,
        explanation=Explanation("shares a family with Hollow Knight", payload) if payload else None,
        **kw,
    )


# --- escaping ---------------------------------------------------------------


def test_esc_neutralises_markup():
    assert esc('<script>alert("x")</script>') == (
        "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    )


def test_card_escapes_a_hostile_title():
    html = card_html(_item(title='<img src=x onerror="alert(1)">'))
    assert "<img" not in html
    assert "onerror" not in html or "&quot;" in html
    assert "&lt;img" in html


def test_card_escapes_ampersands_in_real_titles():
    """Amazon titles genuinely contain '&' — unescaped it breaks the markup."""
    assert "&amp;" in card_html(_item(title="Ratchet & Clank"))


def test_chip_escapes_both_body_and_tooltip():
    html = chip_html("genre", 'Action & "Adventure"')
    assert "&amp;" in html and "&quot;" in html
    assert html.count("<span") == html.count("</span>")


def test_style_attr_drops_empty_values():
    assert style_attr(color=None, background="") == ""
    assert "color:red" in style_attr(color="red")


# --- truncation -------------------------------------------------------------


def test_truncate_counts_visible_characters_not_entities():
    """Truncation runs BEFORE escaping, so '&' costs one character, not five."""
    assert truncate("a & b", 20) == "a & b"
    out = truncate("x" * 50, 10)
    assert len(out) == 10 and out.endswith("…")


def test_long_titles_are_cut_but_kept_in_the_tooltip_free_body():
    html = card_html(_item(title="Q" * 200))
    assert "…" in html
    assert "Q" * 200 not in html


# --- chips ------------------------------------------------------------------


def test_chips_render_in_a_stable_order_regardless_of_input_order():
    unordered = [("sid", "1·2"), ("library", "HK"), ("genre", "RPG"), ("prefix", "L2")]
    assert [k for k, _ in sort_chips(unordered)] == ["prefix", "library", "genre", "sid"]


def test_unknown_chip_kind_degrades_rather_than_disappears():
    html = chip_html("totally-new-kind", "value")
    assert "value" in html and "rs-chip" in html


def test_chip_overflow_is_counted_not_dropped_silently():
    pairs = [("genre", f"g{i}") for i in range(9)]
    assert "+3" in chips_html(pairs, limit=6)


def test_item_chips_prefer_the_audited_evidence_payload():
    """Evidence is the audited source; item fields are only a fallback."""
    kinds = [k for k, _ in item_chips(_item())]
    assert "prefix" in kinds and "library" in kinds


def test_item_chips_fall_back_when_there_is_nothing_to_audit():
    """Browse grids and title search have no recommendation to justify."""
    bare = RecItem(idx=1, item_id="X", title="T", genre="RPG", platform="PC", sid=(1, 2, 3, 0))
    assert [k for k, _ in item_chips(bare)] == ["genre", "platform", "sid"]


def test_empty_chip_row_renders_nothing_rather_than_an_empty_box():
    assert chips.chips_html([]) == ""


# --- cards ------------------------------------------------------------------


def test_card_carries_its_lane_accent_so_it_survives_being_moved():
    html = card_html(_item(), lane=LaneId.SID_LLM)
    assert lane_var(LaneId.SID_LLM) in html


def test_day_zero_items_are_badged():
    assert "DAY-ZERO" in card_html(_item(is_day_zero=True))
    assert "DAY-ZERO" not in card_html(_item())


def test_unpersonalised_why_is_styled_distinctly():
    """Honesty made visible: a generic reason must not look like a personal one."""
    personal = card_html(_item(evidence=_payload(personalized=True)))
    generic = card_html(_item(evidence=_payload(personalized=False)))
    assert "rs-why-generic" not in personal
    assert "rs-why-generic" in generic


def test_rank_badge_is_omitted_when_there_is_no_rank():
    assert "rs-rank" not in card_html(_item(rank=0))


# --- lanes ------------------------------------------------------------------


def _response(*lanes: LaneResult) -> RecResponse:
    return RecResponse(
        flow=Flow.SEQUENTIAL, dataset=Dataset.AMAZON, lanes=lanes, candidates_considered=264
    )


def _lane(lane_id: LaneId, ids: list[str], ms: float = 4.0) -> LaneResult:
    items = tuple(RecItem(idx=i, item_id=x, title=x, rank=i + 1) for i, x in enumerate(ids))
    return LaneResult(lane=lane_id, items=items, latency_ms=ms)


def test_item_lane_map_records_every_owner():
    resp = _response(_lane(LaneId.SID_LLM, ["a", "b"]), _lane(LaneId.SASREC, ["b", "c"]))
    owners = item_lane_map(resp)
    assert owners["b"] == frozenset({LaneId.SID_LLM, LaneId.SASREC})
    assert owners["a"] == frozenset({LaneId.SID_LLM})


def test_exclusive_items_is_what_makes_the_comparison_informative():
    resp = _response(_lane(LaneId.SID_LLM, ["a", "b"]), _lane(LaneId.SASREC, ["b", "c"]))
    ex = exclusive_items(resp)
    assert ex[LaneId.SID_LLM] == {"a"}
    assert ex[LaneId.SASREC] == {"c"}


def test_identical_lanes_score_overlap_one():
    """A vacuous comparison must be detectable, not just look impressive."""
    resp = _response(_lane(LaneId.SID_LLM, ["a", "b"]), _lane(LaneId.SASREC, ["a", "b"]))
    assert pairwise_overlap(resp)[(LaneId.SID_LLM, LaneId.SASREC)] == pytest.approx(1.0)
    assert exclusive_items(resp)[LaneId.SID_LLM] == set()


def test_disjoint_lanes_score_overlap_zero():
    resp = _response(_lane(LaneId.SID_LLM, ["a"]), _lane(LaneId.SASREC, ["z"]))
    assert pairwise_overlap(resp)[(LaneId.SID_LLM, LaneId.SASREC)] == pytest.approx(0.0)


def test_unavailable_lanes_are_excluded_from_overlap_maths():
    resp = _response(
        _lane(LaneId.SID_LLM, ["a"]),
        LaneResult(lane=LaneId.SASREC, items=(), unavailable_reason="no history"),
    )
    assert set(exclusive_items(resp)) == {LaneId.SID_LLM}


def test_lane_header_shows_the_mechanism_and_the_glyph():
    html = lane_header_html(_lane(LaneId.SID_LLM, ["a"]), n_exclusive=3)
    assert LaneId.SID_LLM.label in html
    assert "beam search" in html
    assert lane_glyph(LaneId.SID_LLM) in html
    assert "3 only here" in html


def test_unavailable_lane_header_reports_no_timing():
    """Timing on a lane that never ran would be a fabricated measurement."""
    html = lane_header_html(LaneResult(LaneId.SID_LLM, (), unavailable_reason="no history"))
    assert "ms" not in html


# --- panels -----------------------------------------------------------------


def test_backend_banner_surfaces_the_synthetic_warning():
    """The stub must never be demoable as real. Asserted at both ends."""
    from recsys.serving import StubService

    html = backend_banner_html(StubService().health())
    assert "SYNTHETIC" in html and "rs-banner-warn" in html


def test_backend_banner_is_silent_when_there_is_nothing_to_disclose():
    from recsys.contracts import ServiceHealth

    clean = ServiceHealth(backend="Engine", dataset=Dataset.STEAM, catalog_size=10)
    assert backend_banner_html(clean) == ""


def test_banner_kind_falls_back_to_info():
    assert "rs-banner-info" in banner_html("x", "nonsense-kind")


def test_response_stats_report_each_lane_separately():
    resp = _response(_lane(LaneId.SID_LLM, ["a"], ms=3.0), _lane(LaneId.SASREC, ["b"], ms=9.0))
    keys = [k for k, _ in response_stats(resp)]
    assert "candidates" in keys and "total" in keys
    assert "SID-LLM" in keys and "item-ID SASRec" in keys


def test_accept_rate_handles_a_lane_with_no_ratings_yet():
    stats = accept_rate_stats({LaneId.SID_LLM: (0, 0)})
    assert "—" in stats[0][1]


def test_stat_strip_is_empty_for_no_stats():
    assert stat_strip_html([]) == ""


# --- theme ------------------------------------------------------------------


def test_every_lane_has_a_distinct_accent_and_glyph():
    """Lane colour is semantic. Two lanes sharing one would be a real defect."""
    accents = {lane_var(lane) for lane in LaneId}
    glyphs = {lane_glyph(lane) for lane in LaneId}
    assert len(accents) == len(LaneId)
    assert len(glyphs) == len(LaneId)


def test_theme_defines_every_lane_variable_it_promises():
    from ui.theme import CSS

    for lane in LaneId:
        assert lane_var(lane).removeprefix("var(").removesuffix(")") in CSS
