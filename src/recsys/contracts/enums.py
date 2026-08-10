"""Closed vocabularies shared by every component.

These are `StrEnum` rather than bare strings so that a typo in a lane name is a
crash at import time, not a silently-empty results table three hours into a run.
"""

from __future__ import annotations

from enum import StrEnum


class Dataset(StrEnum):
    """The two corpora evaluated under an identical protocol (spec §4)."""

    AMAZON = "amazon_video_games"
    STEAM = "steam"


class Flow(StrEnum):
    """The three entry points a user meets (spec §2).

    The claim under test is that ONE model serves all three, as three prompt
    shapes over the same semantic-ID token language.
    """

    COLD_START = "cold_start"  # genres only, no history      -> claim C4
    SEQUENTIAL = "sequential"  # history -> next item          -> claim C1
    INTENT = "intent"  # history + free text           -> claim C5


class LaneId(StrEnum):
    """A ranking lane = one model producing an ordered top-K.

    SID_LLM is the primary recommender; SASREC is the baseline; POPULARITY is
    the floor. RETRIEVAL is not a claim-bearing lane — it is the always-available
    fast path (FAISS + co-visitation) that also backstops cold start.
    """

    SID_LLM = "sid_llm"
    SASREC = "sasrec"
    POPULARITY = "popularity"
    RETRIEVAL = "retrieval"

    @property
    def label(self) -> str:
        return {
            LaneId.SID_LLM: "SID-LLM (primary)",
            LaneId.SASREC: "item-ID SASRec (baseline)",
            LaneId.POPULARITY: "Popularity (floor)",
            LaneId.RETRIEVAL: "Retrieval (fast path)",
        }[self]

    @property
    def blurb(self) -> str:
        """One line the UI shows under the lane header, and that a reviewer can check."""
        return {
            LaneId.SID_LLM: "trie-constrained beam search over 4 semantic-ID tokens",
            LaneId.SASREC: "dot-product over learned item-ID embeddings",
            LaneId.POPULARITY: "training-set interaction counts, no personalisation",
            LaneId.RETRIEVAL: "FAISS cosine + co-visitation, fused by RRF",
        }[self]


class Verdict(StrEnum):
    """A user's reaction to a recommendation — the live accept-rate signal (spec §7)."""

    ACCEPT = "accept"
    REJECT = "reject"
