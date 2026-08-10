"""Smoke tests for the evidence contract itself (spec §6).

These test the *rules*, not any model: R1 (only payload fields are admissible),
R2 (name which library item drove it), R3 (chips render), and the counterfactual
swap that claim C6 is measured with.
"""

from __future__ import annotations

import pytest

from recsys.contracts import (
    CandidateFacts,
    EvidencePayload,
    Explanation,
    LaneId,
    LaneSignal,
    LibraryEntry,
    RagSnippet,
    SidRelationship,
)

pytestmark = pytest.mark.smoke


HOLLOW = LibraryEntry("B01", "Hollow Knight", "Metroidvania", "PC")
ORI = LibraryEntry("B02", "Ori and the Blind Forest", "Metroidvania", "PC")
CANDIDATE = CandidateFacts(
    item_id="B99",
    title="Blasphemous",
    genre="Metroidvania",
    platform="PC",
    description_snippet="A punishing 2D action-platformer set in a cursed land.",
)
REL = SidRelationship(
    candidate_sid=(12, 45, 200, 1),
    shared_prefix_depth=2,
    matched_library_titles=("Hollow Knight", "Ori and the Blind Forest"),
    cluster_summary="hand-drawn 2D exploration platformers",
    cluster_size=37,
)


def payload(**kw) -> EvidencePayload:
    base = {
        "candidate": CANDIDATE,
        "lane_signal": LaneSignal(LaneId.SID_LLM, rank=1, score=0.83),
        "user_library": (HOLLOW, ORI),
        "sid_relationship": REL,
    }
    return EvidencePayload(**{**base, **kw})


# --- R1: the admissible fact set ------------------------------------------


def test_claim_surface_exposes_every_populated_field():
    facts = payload().claim_surface()
    assert facts["candidate_title"] == "Blasphemous"
    assert facts["sid_shared_depth"] == "2"
    assert facts["sid_shared_prefix"] == "12·45"
    assert "Hollow Knight" in facts["sid_matched_library_items"]
    assert facts["lane"] == LaneId.SID_LLM.label


def test_claim_surface_omits_empty_fields():
    """An empty field must not appear as a fact — a judge would treat '' as support."""
    bare = EvidencePayload(
        candidate=CandidateFacts(item_id="X", title="Untitled"),
        lane_signal=LaneSignal(LaneId.POPULARITY, rank=1, score=0.0),
    )
    facts = bare.claim_surface()
    assert set(facts) == {"candidate_title", "lane", "lane_rank", "lane_score"}
    assert "sid_shared_prefix" not in facts


def test_rag_snippets_are_individually_addressable():
    p = payload(
        rag_evidence=(
            RagSnippet("Steam reviews", "players highlight the exploration loop"),
            RagSnippet("PC Gamer", "one of the best metroidvanias of the year"),
        )
    )
    facts = p.claim_surface()
    assert facts["rag_0"].startswith("Steam reviews:")
    assert facts["rag_1"].startswith("PC Gamer:")


# --- R2: name the library item that drove it -------------------------------


def test_groundable_payload_has_no_violations():
    p = payload()
    assert p.is_groundable
    assert p.is_personalized, "the explainer is allowed to name Hollow Knight / Ori"


def test_claiming_a_prefix_link_without_naming_it_is_a_breach():
    """Exactly the 'because you like action games' template case R2 bans."""
    p = payload(sid_relationship=SidRelationship(candidate_sid=(1, 2, 3, 0), shared_prefix_depth=2))
    assert not p.is_groundable
    assert any("R2" in v for v in p.violations())


def test_naming_a_driver_with_no_structural_basis_is_a_breach():
    p = payload(
        sid_relationship=SidRelationship(
            candidate_sid=(1, 2, 3, 0),
            shared_prefix_depth=0,
            matched_library_titles=("Hollow Knight",),
        )
    )
    assert any("shared_prefix_depth=0" in v for v in p.violations())


def test_matched_titles_must_actually_be_in_the_library():
    """Guards the failure where the explainer cites a game the user never played."""
    p = payload(
        sid_relationship=SidRelationship(
            candidate_sid=(1, 2, 3, 0),
            shared_prefix_depth=1,
            matched_library_titles=("Celeste",),
        )
    )
    assert not p.is_groundable
    assert any("Celeste" in v for v in p.violations())


def test_popularity_floor_is_groundable_but_not_personalized():
    """The floor is popular for everyone. Demanding a personal driver here would
    manufacture the very template R2 exists to ban, so it must stay legal."""
    p = payload(
        lane_signal=LaneSignal(LaneId.POPULARITY, rank=1, score=0.0),
        sid_relationship=SidRelationship(candidate_sid=(12, 45, 200, 1)),
    )
    assert p.is_groundable
    assert not p.is_personalized


def test_cold_start_payload_with_no_library_is_groundable():
    """A brand-new user has no library, so R2 cannot apply."""
    p = payload(user_library=(), sid_relationship=SidRelationship())
    assert p.is_groundable
    assert not p.is_personalized


def test_untitled_candidate_is_a_violation():
    p = payload(candidate=CandidateFacts(item_id="X", title=""))
    assert any("title" in v for v in p.violations())


# --- R3: what the UI renders ------------------------------------------------


def test_chips_include_the_prefix_match_and_each_library_driver():
    kinds = [k for k, _ in payload().chips()]
    assert kinds.count("library") == 2
    assert "prefix" in kinds and "sid" in kinds


def test_prefix_text_is_the_shared_head_only():
    assert REL.prefix_text == "12·45"
    assert REL.sid_text == "12·45·200·1"


# --- C6: the counterfactual probe -------------------------------------------


def test_with_candidate_keeps_the_user_and_swaps_the_item():
    original = payload()
    other = CandidateFacts(item_id="B77", title="Stardew Valley", genre="Farming Sim")
    swapped = original.with_candidate(other)

    assert swapped.candidate.title == "Stardew Valley"
    assert swapped.user_library == original.user_library
    assert swapped.lane_signal == original.lane_signal
    # RAG evidence was fetched for the ORIGINAL title; carrying it over would
    # leak support for claims about a different game.
    assert swapped.rag_evidence == ()


def test_swapping_changes_the_admissible_facts():
    a = payload()
    b = a.with_candidate(CandidateFacts(item_id="B77", title="Stardew Valley"))
    assert a.claim_surface() != b.claim_surface()


def test_payloads_are_immutable():
    """Frozen on purpose: an explanation audited later must show the payload it
    was actually generated from, not one mutated afterwards."""
    with pytest.raises(AttributeError):
        payload().candidate = CANDIDATE  # type: ignore[misc]


# --- Explanation ------------------------------------------------------------


def test_faithfulness_is_none_until_judged():
    assert Explanation("shares a family with Hollow Knight", payload()).faithfulness is None


def test_faithfulness_is_the_supported_fraction():
    exp = Explanation("…", payload(), supported_claims=3, total_claims=4)
    assert exp.faithfulness == pytest.approx(0.75)
