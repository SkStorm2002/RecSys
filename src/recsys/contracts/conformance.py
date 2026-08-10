"""One test suite that EVERY `RecommenderService` implementation must pass.

Written once here, inherited by each backend's own tests:

    # src/recsys/serving/tests/test_stub.py
    class TestStub(RecommenderServiceContract):
        @pytest.fixture
        def service(self):
            return StubService()

The point: the stub, the v1-artifact adapter and the real v2 engine are held to
identical behaviour, so "it worked against the stub" actually predicts "it works
against the engine". Without this, a Protocol is just a comment.

Only invariants that must hold for any backend live here. Anything about a
specific model's *quality* belongs in that component's own tests.
"""

from __future__ import annotations

from typing import Any

import pytest

from recsys.contracts.enums import Flow, LaneId
from recsys.contracts.evidence import Explanation
from recsys.contracts.results import RecItem, RecResponse
from recsys.contracts.service import RecommenderService


@pytest.mark.smoke
class RecommenderServiceContract:
    """Subclass and supply a `service` fixture."""

    # -- structural -----------------------------------------------------------

    def test_satisfies_protocol(self, service: RecommenderService) -> None:
        assert isinstance(service, RecommenderService)

    def test_health_reports_a_catalog(self, service: RecommenderService) -> None:
        h = service.health()
        assert h.catalog_size > 0, "a service with an empty catalog cannot recommend"
        assert h.backend, "health() must name which backend answered"

    def test_facets_respect_the_genre_cap(self, service: RecommenderService) -> None:
        f = service.facets()
        assert f.genres, "onboarding needs at least one genre"
        assert f.max_genre_picks >= 1

    # -- the three flows ------------------------------------------------------

    def test_cold_start_needs_no_history(self, service: RecommenderService) -> None:
        genres = list(service.facets().genres)[:2]
        resp = service.cold_start(genres, k=5)
        self._assert_well_formed(resp, Flow.COLD_START, k=5)

    def test_sequential_uses_history(self, service: RecommenderService) -> None:
        history = self._some_history(service)
        resp = service.sequential(history, k=5)
        self._assert_well_formed(resp, Flow.SEQUENTIAL, k=5)

    def test_intent_reads_the_text(self, service: RecommenderService) -> None:
        """Two different intents must not produce identical lists.

        This is the exact v1 defect the v2 spec supersedes: a chat lane that
        accepted the user's message and discarded it. A backend that ignores
        `text` fails here.
        """
        history = self._some_history(service)
        a = service.intent("relaxing farming and life sim", history, k=10)
        b = service.intent("brutal competitive first person shooter", history, k=10)
        self._assert_well_formed(a, Flow.INTENT, k=10)
        assert a.query, "the response must echo the query it answered"
        ids_a = [i.item_id for i in a.available_lanes[0].items]
        ids_b = [i.item_id for i in b.available_lanes[0].items]
        assert ids_a != ids_b, "intent flow ignored the text (the v1 failure mode)"

    def test_refine_carries_state(self, service: RecommenderService) -> None:
        history = self._some_history(service)
        first = service.intent("open world story mode", history, k=5)
        second = service.refine("shorter", first, history, k=5)
        self._assert_well_formed(second, Flow.INTENT, k=5)

    # -- no self-recommendation ------------------------------------------------

    def test_never_recommends_an_item_already_in_the_library(
        self, service: RecommenderService
    ) -> None:
        history = self._some_history(service)
        owned = {service.item(i).item_id for i in history}
        resp = service.sequential(history, k=10)
        for lane in resp.available_lanes:
            clash = owned & {i.item_id for i in lane.items}
            assert not clash, f"{lane.lane} recommended owned items: {clash}"

    # -- ranking hygiene -------------------------------------------------------

    def test_lanes_are_ranked_and_deduplicated(self, service: RecommenderService) -> None:
        resp = service.sequential(self._some_history(service), k=10)
        for lane in resp.available_lanes:
            ranks = [i.rank for i in lane.items]
            assert ranks == sorted(ranks), f"{lane.lane} items are not in rank order"
            assert ranks == list(range(1, len(ranks) + 1)), f"{lane.lane} ranks are not 1..n"
            ids = [i.item_id for i in lane.items]
            assert len(set(ids)) == len(ids), f"{lane.lane} returned duplicates"

    def test_unavailable_lanes_explain_themselves(self, service: RecommenderService) -> None:
        resp = service.sequential(self._some_history(service), k=5)
        for lane in resp.lanes:
            if not lane.available:
                assert lane.unavailable_reason, "an unavailable lane must say why"
                assert not lane.items, "an unavailable lane must not return items"

    # -- explanation contract (C6) --------------------------------------------

    def test_explanations_are_bound_to_groundable_evidence(
        self, service: RecommenderService
    ) -> None:
        history = self._some_history(service)
        resp = service.sequential(history, k=5)
        item = resp.available_lanes[0].items[0]
        exp = service.explain(item, history)
        assert isinstance(exp, Explanation)
        assert exp.text.strip(), "an explanation must not be empty"
        assert exp.evidence.violations() == [], (
            f"explanation generated from a payload that breaches the evidence "
            f"contract: {exp.evidence.violations()}"
        )

    def test_counterfactual_evidence_swap_is_wired(self, service: RecommenderService) -> None:
        """The payload must support the counterfactual probe (spec §6/C6)."""
        history = self._some_history(service)
        resp = service.sequential(history, k=5)
        items = resp.available_lanes[0].items
        a, b = service.explain(items[0], history), service.explain(items[1], history)
        swapped = a.evidence.with_candidate(b.evidence.candidate, b.evidence.sid_relationship)
        assert swapped.candidate.item_id == b.evidence.candidate.item_id
        assert swapped.user_library == a.evidence.user_library

    # -- catalog surfaces ------------------------------------------------------

    def test_browse_paginates(self, service: RecommenderService) -> None:
        first = service.browse(limit=6, offset=0)
        second = service.browse(limit=6, offset=6)
        assert first, "browse returned nothing — onboarding grid would be empty"
        assert [i.item_id for i in first] != [i.item_id for i in second]

    def test_search_titles_matches(self, service: RecommenderService) -> None:
        sample = service.browse(limit=1)[0]
        needle = sample.title.split()[0]
        hits = service.search_titles(needle, limit=20)
        assert any(needle.lower() in h.title.lower() for h in hits)

    # -- feedback --------------------------------------------------------------

    def test_accept_rates_are_reported_per_lane(self, service: RecommenderService) -> None:
        rates = service.accept_rates()
        assert all(isinstance(k, LaneId) for k in rates)
        assert all(a <= n for a, n in rates.values()), "accepts cannot exceed rated"

    # -- helpers ---------------------------------------------------------------

    @staticmethod
    def _some_history(service: RecommenderService) -> list[int]:
        return [i.idx for i in service.browse(limit=3)]

    @staticmethod
    def _assert_well_formed(resp: RecResponse, flow: Flow, k: int) -> None:
        assert resp.flow is flow
        assert resp.lanes, "a response with no lanes at all is a bug, not a result"
        assert resp.available_lanes, "every lane was unavailable"
        for lane in resp.available_lanes:
            assert len(lane.items) <= k, f"{lane.lane} returned more than k items"
            assert lane.items, f"{lane.lane} is marked available but returned nothing"
            for item in lane.items:
                _assert_renderable(item)


def _assert_renderable(item: Any) -> None:
    assert isinstance(item, RecItem)
    assert item.title.strip(), f"item {item.item_id} has no title — the card would be blank"
    assert item.item_id, "every item needs a stable dataset id for logging"
