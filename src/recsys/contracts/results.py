"""What a recommender hands back, and what the UI is allowed to assume.

`RecResponse` carries per-lane results side by side because the product screen
and the results table in spec §11 are the same comparison: SID-LLM (primary)
against item-ID SASRec (baseline) against popularity (floor), on identical
candidates under an identical protocol. Making the lanes parallel in the type
means the UI cannot accidentally show one lane's timing next to another's items.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from recsys.contracts.enums import Dataset, Flow, LaneId
from recsys.contracts.evidence import EvidencePayload, Explanation


@dataclass(frozen=True, slots=True)
class RecItem:
    """One recommended game, ready to render.

    `idx` is the catalog row index — the invariant that ties embeddings.npy,
    semantic_ids.npy and the items table together. `item_id` is the dataset's
    own identifier (an Amazon ASIN or a Steam appid) and is what gets logged,
    because row indices change whenever the catalog is re-filtered.
    """

    idx: int
    item_id: str
    title: str
    score: float = 0.0
    rank: int = 0
    sid: tuple[int, ...] = ()
    genre: str = ""
    platform: str = ""
    popularity: int = 0
    #: True for items injected after training (day-zero / live RAG ingestion, C3).
    is_day_zero: bool = False
    evidence: EvidencePayload | None = None
    explanation: Explanation | None = None

    @property
    def sid_text(self) -> str:
        return "·".join(str(c) for c in self.sid)

    @property
    def why(self) -> str:
        """The one-line 'why' under the card, or '' if not yet explained."""
        return self.explanation.text if self.explanation else ""


@dataclass(frozen=True, slots=True)
class LaneResult:
    """One model's ranked top-K, plus what it cost to produce."""

    lane: LaneId
    items: tuple[RecItem, ...]
    latency_ms: float = 0.0
    #: Set when a lane could not run (no checkpoint, empty history, …). The UI
    #: shows the reason rather than an empty column, so a missing model is never
    #: mistaken for a model that returned nothing.
    unavailable_reason: str | None = None

    @property
    def available(self) -> bool:
        return self.unavailable_reason is None


@dataclass(frozen=True, slots=True)
class RecResponse:
    """The full answer to one user action, across every lane."""

    flow: Flow
    dataset: Dataset
    lanes: tuple[LaneResult, ...] = ()
    #: How many items the ranking lanes actually scored. For SID-LLM this is the
    #: beam width, NOT the catalog size — that difference is claim C2.
    candidates_considered: int = 0
    retrieval_ms: float = 0.0
    #: Human-readable provenance of the candidate set, shown in the UI.
    source: str = ""
    #: Echo of the free-text query for INTENT/refinement flows.
    query: str = ""

    def lane(self, lane_id: LaneId) -> LaneResult | None:
        return next((ln for ln in self.lanes if ln.lane == lane_id), None)

    @property
    def available_lanes(self) -> tuple[LaneResult, ...]:
        return tuple(ln for ln in self.lanes if ln.available)

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + sum(ln.latency_ms for ln in self.lanes)


@dataclass(frozen=True, slots=True)
class Facets:
    """Onboarding vocabulary. Steam supplies 22 native genres; Amazon's are inferred."""

    genres: tuple[str, ...] = ()
    platforms: tuple[str, ...] = ()
    #: True when genres come from the dataset itself rather than a zero-shot
    #: sidecar. The UI says so, because spec §3/C4 reports the two separately.
    genres_are_native: bool = False
    #: Spec §2: the onboarding step is "pick up to 3 genres".
    max_genre_picks: int = 3


@dataclass(frozen=True, slots=True)
class ArtifactStamp:
    """Provenance for one loaded artifact (build notes §1).

    Serving asserts these against the training config and refuses to start on a
    mismatch — that is what prevents train/serve drift, e.g. an SID map built by
    a different RQ-VAE than the one whose codebook the LLM was trained against.
    """

    name: str
    path: str
    exists: bool
    sha1: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ServiceHealth:
    """Everything the status page needs, and everything a demo should disclose."""

    backend: str
    dataset: Dataset
    catalog_size: int
    device: str = "cpu"
    lanes: dict[LaneId, str] = field(default_factory=dict)  # lane -> "ready" | reason
    artifacts: tuple[ArtifactStamp, ...] = ()
    #: Non-fatal problems worth showing (stale artifact, missing labels, …).
    warnings: tuple[str, ...] = ()
    config_hash: str = ""
    git_sha: str = ""

    @property
    def ready_lanes(self) -> tuple[LaneId, ...]:
        return tuple(k for k, v in self.lanes.items() if v == "ready")


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    """One 👍/👎 — the source of the live per-lane accept rate in spec §7."""

    lane: LaneId
    item_id: str
    title: str
    rank: int
    verdict: str
    flow: Flow
    timestamp: str = ""
