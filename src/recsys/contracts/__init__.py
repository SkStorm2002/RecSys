"""The seam. Depends on nothing; everything depends on it.

Import from here, not from the submodules — the split into enums/evidence/results/
service is an organisational detail and may change.
"""

from recsys.contracts.enums import Dataset, Flow, LaneId, Verdict
from recsys.contracts.evidence import (
    CandidateFacts,
    EvidencePayload,
    Explanation,
    LaneSignal,
    LibraryEntry,
    RagSnippet,
    SidRelationship,
)
from recsys.contracts.results import (
    ArtifactStamp,
    Facets,
    FeedbackEvent,
    LaneResult,
    RecItem,
    RecResponse,
    ServiceHealth,
)
from recsys.contracts.service import RecommenderService

__all__ = [
    "ArtifactStamp",
    "CandidateFacts",
    "Dataset",
    "EvidencePayload",
    "Explanation",
    "Facets",
    "FeedbackEvent",
    "Flow",
    "LaneId",
    "LaneResult",
    "LaneSignal",
    "LibraryEntry",
    "RagSnippet",
    "RecItem",
    "RecResponse",
    "RecommenderService",
    "ServiceHealth",
    "SidRelationship",
    "Verdict",
]
