"""The types that cross component boundaries.

`prefix_depth` and `Evidence.violations` are tested hardest because the whole
explanation layer rests on them, and both fail *quietly* when wrong — a bad
prefix depth still produces an explanation that reads fine.
"""

from __future__ import annotations

import pytest

from gamerec.core.types import Evidence, Lane, Ranked, SemanticId, Split

pytestmark = pytest.mark.smoke


class TestPrefixDepth:
    def test_counts_shared_leading_codes(self):
        hollow_knight = SemanticId((12, 45, 200, 1))
        ori = SemanticId((12, 45, 187, 0))
        assert hollow_knight.prefix_depth(ori) == 2

    def test_no_shared_prefix_is_zero(self):
        assert SemanticId((12, 45, 200, 1)).prefix_depth(SemanticId((41, 3, 88, 0))) == 0

    def test_tie_break_code_is_excluded(self):
        """It's an arbitrary counter — sharing it means nothing semantically.

        Two games on the same three codes are near-twins; that is depth 3, and
        the fourth code must not inflate it to 4.
        """
        a = SemanticId((12, 45, 200, 0))
        b = SemanticId((12, 45, 200, 0))
        assert a.prefix_depth(b) == 3

    def test_is_symmetric(self):
        a, b = SemanticId((12, 45, 200, 1)), SemanticId((12, 99, 187, 0))
        assert a.prefix_depth(b) == b.prefix_depth(a) == 1

    def test_stops_at_the_first_difference(self):
        """A later coincidental match must not resume the count."""
        a = SemanticId((12, 45, 200, 1))
        b = SemanticId((12, 99, 200, 1))
        assert a.prefix_depth(b) == 1

    def test_renders_as_an_address(self):
        assert str(SemanticId((12, 45, 200, 1))) == "(12, 45, 200, 1)"


class TestRanked:
    def test_carries_its_own_latency(self):
        r = Ranked(lane=Lane.SIDLLM, item_ids=(1, 2, 3), latency_ms=12.5)
        assert r.lane is Lane.SIDLLM
        assert r.latency_ms == 12.5

    def test_scores_must_match_items(self):
        with pytest.raises(ValueError, match="2 scores for 3 items"):
            Ranked(lane=Lane.SASREC, item_ids=(1, 2, 3), scores=(0.9, 0.8))

    def test_scores_are_optional(self):
        assert Ranked(lane=Lane.POPULARITY, item_ids=(1, 2)).scores == ()


class TestEvidence:
    def test_a_grounded_payload_has_no_violations(self):
        e = Evidence(
            candidate_title="Blasphemous",
            library_titles=("Hollow Knight", "Ori"),
            driver_titles=("Hollow Knight",),
            shared_prefix_depth=2,
            lane=Lane.SIDLLM,
        )
        assert e.violations() == []
        assert e.is_personalized

    def test_prefix_claimed_without_a_driver_is_a_violation(self):
        e = Evidence(candidate_title="X", shared_prefix_depth=2)
        assert "names no library game" in e.violations()[0]

    def test_driver_named_without_a_prefix_is_a_violation(self):
        e = Evidence(candidate_title="X", library_titles=("A",), driver_titles=("A",))
        assert "records no shared prefix" in e.violations()[0]

    def test_citing_a_game_outside_the_library_is_a_violation(self):
        e = Evidence(
            candidate_title="X",
            library_titles=("A",),
            driver_titles=("B",),
            shared_prefix_depth=1,
        )
        assert "cites games not in the library" in e.violations()[0]
        assert "'B'" in e.violations()[0]

    def test_popularity_floor_is_not_personalized(self):
        """It is popular for everyone.

        Requiring it to name a driver would force it to manufacture exactly the
        template the evidence contract exists to ban.
        """
        e = Evidence(candidate_title="Counter-Strike", lane=Lane.POPULARITY)
        assert not e.is_personalized
        assert e.violations() == []


def test_lane_and_split_are_closed_sets():
    """A typo becomes an import-time crash, not a silently empty column."""
    assert {lane.value for lane in Lane} == {"popularity", "sasrec", "sidllm", "fusion"}
    assert {split.value for split in Split} == {"loo", "temporal"}
