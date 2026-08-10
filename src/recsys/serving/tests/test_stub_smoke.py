"""Smoke tests for StubService.

The bulk of the coverage is inherited: `RecommenderServiceContract` is the same
suite the v1 adapter and the real engine will be held to. Only stub-specific
behaviour is asserted below.
"""

from __future__ import annotations

import pytest

from recsys.contracts import Flow, LaneId
from recsys.contracts.conformance import RecommenderServiceContract
from recsys.serving.stub import StubService, _prefix_depth


@pytest.fixture
def service() -> StubService:
    return StubService()


class TestStubConformance(RecommenderServiceContract):
    """Inherits every invariant a RecommenderService must satisfy."""

    @pytest.fixture
    def service(self) -> StubService:
        return StubService()


pytestmark = pytest.mark.smoke


# --- catalog shape ----------------------------------------------------------


def test_catalog_is_deterministic():
    """Two instances must be identical, or UI screenshots and tests drift."""
    a, b = StubService(), StubService()
    assert [i.item_id for i in a.browse(limit=50)] == [i.item_id for i in b.browse(limit=50)]
    assert a.health().catalog_size == b.health().catalog_size


def test_semantic_ids_cluster_by_subgenre():
    """The stub is only useful if its SIDs are hierarchical like the real ones."""
    svc = StubService()
    by_sub: dict[str, list[tuple[int, ...]]] = {}
    for it in svc._items:
        by_sub.setdefault(it.subgenre, []).append(it.sid)
    for sids in by_sub.values():
        assert len({s[:2] for s in sids}) == 1, "a subgenre must share its (L0, L1) prefix"
    # …and different genres must not collide at L0.
    l0_by_genre = {it.genre: it.sid[0] for it in svc._items}
    assert len(set(l0_by_genre.values())) == len(l0_by_genre)


def test_health_warns_loudly_that_it_is_synthetic():
    """A stub must never be mistakable for a real backend in a demo."""
    warnings = StubService().health().warnings
    assert warnings and "SYNTHETIC" in warnings[0]


# --- lanes disagree ---------------------------------------------------------


def test_lanes_produce_different_orderings(service: StubService):
    """If every lane returned the same list the side-by-side comparison — the
    whole point of the product screen — would be vacuous."""
    history = [i.idx for i in service.browse(genres=["Metroidvania"], limit=3)]
    resp = service.sequential(history, k=10)
    orderings = {ln.lane: tuple(i.item_id for i in ln.items) for ln in resp.available_lanes}
    assert len(set(orderings.values())) == len(orderings), "lanes returned identical lists"


def test_sid_lane_prefers_shared_ancestry(service: StubService):
    history = [i.idx for i in service.browse(genres=["Farming Sim"], limit=3)]
    hist_sids = [service._items[i].sid for i in history]
    lane = service.sequential(history, k=5).lane(LaneId.SID_LLM)
    assert lane is not None
    for item in lane.items:
        assert max(_prefix_depth(item.sid, h) for h in hist_sids) >= 1


def test_popularity_lane_ignores_the_library(service: StubService):
    """The floor must not be personalised — that is what makes it a floor.

    It still excludes owned items (a conformance invariant), so two different
    libraries give different *sets*. What must not vary is the ORDER: strictly
    by interaction count, with no reference to the history.
    """
    for genres in (["Horror"], ["Racing"], ["Puzzle"]):
        history = [i.idx for i in service.browse(genres=genres, limit=3)]
        lane = service.sequential(history, k=8).lane(LaneId.POPULARITY)
        assert lane is not None
        pops = [i.popularity for i in lane.items]
        assert pops == sorted(pops, reverse=True), f"floor reordered for {genres}: {pops}"


# --- intent -----------------------------------------------------------------


def test_intent_surfaces_topically_relevant_items(service: StubService):
    resp = service.intent("relaxing cozy farming", k=5)
    top = resp.available_lanes[0].items
    assert any("Farming" in i.genre for i in top)


def test_refine_accumulates_the_query(service: StubService):
    first = service.intent("co-op multiplayer", k=5)
    second = service.refine("shorter", first, k=5)
    assert "co-op" in second.query and "shorter" in second.query
    assert second.flow is Flow.INTENT


# --- evidence ---------------------------------------------------------------


def test_every_returned_item_carries_a_groundable_payload(service: StubService):
    history = [i.idx for i in service.browse(limit=3)]
    resp = service.sequential(history, k=10)
    for lane in resp.available_lanes:
        for item in lane.items:
            assert item.evidence is not None
            assert item.evidence.violations() == [], item.evidence.violations()


def test_popularity_items_are_not_claimed_as_personalised(service: StubService):
    history = [i.idx for i in service.browse(limit=3)]
    lane = service.sequential(history, k=5).lane(LaneId.POPULARITY)
    assert lane is not None
    for item in lane.items:
        assert item.evidence is not None
        assert not item.evidence.is_personalized
        assert "not a personalised pick" in item.why


def test_sid_lane_explanations_name_a_library_item(service: StubService):
    history = [i.idx for i in service.browse(genres=["CRPG"], limit=3)]
    titles = {service._items[i].title for i in history}
    lane = service.sequential(history, k=5).lane(LaneId.SID_LLM)
    assert lane is not None
    for item in lane.items:
        assert any(t in item.why for t in titles), f"R2 breach in: {item.why}"


# --- day-zero ingestion -----------------------------------------------------


def test_ingested_item_is_immediately_recommendable(service: StubService):
    before = service.health().catalog_size
    live = service.ingest_live_item("Hollow Knight: Silksong")

    assert live.is_day_zero and live.popularity == 0
    assert service.health().catalog_size == before + 1
    assert len(live.sid) == 4, "the frozen quantizer must emit a full semantic ID"

    # It must be REACHABLE by the generative lane with zero interactions and no
    # retraining — that is the entire point of claim C3. A user whose library sits
    # in the same semantic family should see it surface.
    neighbours = [i.idx for i in service.browse(genres=[live.genre], limit=3)]
    lane = service.sequential(neighbours, k=25).lane(LaneId.SID_LLM)
    assert lane is not None
    assert live.item_id in {i.item_id for i in lane.items}, (
        "a day-zero item was not reachable from a same-family library — "
        "this is the LIGER cold-start failure mode the spec warns about"
    )


def test_ingestion_is_deterministic():
    assert (
        StubService().ingest_live_item("Some Game 2026").sid
        == StubService().ingest_live_item("Some Game 2026").sid
    )


# --- feedback ---------------------------------------------------------------


def test_accept_rate_tracks_logged_events(service: StubService):
    from recsys.contracts import FeedbackEvent, Verdict

    for verdict in (Verdict.ACCEPT, Verdict.ACCEPT, Verdict.REJECT):
        service.log_feedback(
            FeedbackEvent(LaneId.SID_LLM, "STUB00001", "X", 1, verdict, Flow.SEQUENTIAL)
        )
    assert service.accept_rates()[LaneId.SID_LLM] == (2, 3)
