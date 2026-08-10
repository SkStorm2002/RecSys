"""`RecommenderService` — the seam between the UI and everything behind it.

This Protocol is the single most important file in the repo's structure. The UI
imports it and nothing else; every backend (the synthetic stub, the v1-artifact
adapter, the real v2 engine) implements it. That gives three properties worth
the ceremony:

  1. The UI can be built and smoke-tested before a single model exists, and does
     not change when the models land.
  2. Any component can be swapped mid-cascade (RQ-VAE sweep, LIGER fusion on/off)
     without a UI edit.
  3. The ablations in spec §11 become "instantiate a different service", not
     "fork the app".

It is a `Protocol`, not an ABC, deliberately: implementations do not inherit from
it, so a component never needs to import a base class it does not otherwise use.
Conformance is checked statically by mypy and at runtime by the shared contract
test suite that every implementation is pointed at.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from recsys.contracts.enums import LaneId
from recsys.contracts.evidence import Explanation
from recsys.contracts.results import (
    Facets,
    FeedbackEvent,
    RecItem,
    RecResponse,
    ServiceHealth,
)


@runtime_checkable
class RecommenderService(Protocol):
    """One model, three flows (spec §2), plus the demo and audit surfaces."""

    # -- the three flows -----------------------------------------------------

    def cold_start(
        self,
        genres: Sequence[str],
        platforms: Sequence[str] = (),
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        """No history exists yet — genres only. Claim C4.

        `genres` is capped by `facets().max_genre_picks` (3 in the spec).
        """
        ...

    def sequential(
        self,
        history: Sequence[int],
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        """Continue the user's sequence. Claim C1.

        `history` is catalog row indices, oldest -> newest.
        """
        ...

    def intent(
        self,
        text: str,
        history: Sequence[int] = (),
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        """Free-text intent, optionally conditioned on history. Claim C5.

        The v2 contract is that the model READS `text` — the v1 failure this
        supersedes was a chat lane that accepted the message and discarded it.
        """
        ...

    def refine(
        self,
        text: str,
        previous: RecResponse,
        history: Sequence[int] = (),
        k: int = 10,
    ) -> RecResponse:
        """Multi-turn refinement: "shorter", "less grindy", "co-op instead".

        Re-generates conditioned on carried state rather than filtering the
        previous list — filtering can only ever remove items.
        """
        ...

    # -- explanation (claim C6) ----------------------------------------------

    def explain(self, item: RecItem, history: Sequence[int] = ()) -> Explanation:
        """Produce a grounded 'why' for one item, bound to its evidence payload.

        Separate from the flows because explanation is expensive and the UI only
        needs it for the card the user actually opened.
        """
        ...

    # -- catalog surfaces ----------------------------------------------------

    def facets(self) -> Facets:
        """Genre/platform vocabulary for onboarding."""
        ...

    def search_titles(self, query: str, limit: int = 10) -> list[RecItem]:
        """Substring/fuzzy title lookup, for building a library by name. No model."""
        ...

    def browse(
        self,
        genres: Sequence[str] = (),
        platforms: Sequence[str] = (),
        limit: int = 12,
        offset: int = 0,
    ) -> list[RecItem]:
        """The onboarding pick-your-games grid. Pure metadata, instant."""
        ...

    def item(self, idx: int) -> RecItem:
        """Look up one catalog row."""
        ...

    # -- the day-zero demo (spec §7, tier 2) ---------------------------------

    def ingest_live_item(self, title: str) -> RecItem:
        """Fetch a post-cutoff game, embed it, quantize with the FROZEN RQ-VAE,
        insert into the trie — and make it immediately recommendable.

        No retraining, no new parameters. This is claim C3 as thirty seconds of
        live demo instead of a table row, and it is the thing an item-ID model
        cannot do at all.
        """
        ...

    # -- audit ----------------------------------------------------------------

    def health(self) -> ServiceHealth: ...

    def log_feedback(self, event: FeedbackEvent) -> None:
        """Append to the feedback log that drives the live accept-rate strip."""
        ...

    def accept_rates(self) -> dict[LaneId, tuple[int, int]]:
        """lane -> (accepts, rated). Shown on screen during a demo."""
        ...
