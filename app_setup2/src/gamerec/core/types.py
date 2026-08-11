"""The handful of types that cross component boundaries.

Kept small on purpose. The real interface between stages is an artifact on disk
(see log_docs/01_ARCHITECTURE.md); these are for values passed *within* a
process — a ranked list handed to the evaluator, an evidence payload handed to
the explainer.

The previous build defined a 14-method service Protocol before any model
existed and never recovered. Nothing here is added until a second caller needs
it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Lane(StrEnum):
    """Which model produced a ranked list.

    A closed set, so a typo is an import-time crash rather than a silently
    empty column in a results table.
    """

    POPULARITY = "popularity"
    SASREC = "sasrec"
    SIDLLM = "sidllm"
    FUSION = "fusion"


class Split(StrEnum):
    """Which evaluation protocol produced a number.

    Both are reported: leave-one-out for comparability with published SASRec
    and TIGER numbers, temporal for honesty and for anything cold-start. Where
    they disagree, that disagreement is a finding.
    """

    LOO = "loo"
    TEMPORAL = "temporal"


@dataclass(frozen=True, slots=True)
class SemanticId:
    """A game's address: three learned codes plus a collision breaker.

    The tie-break code is what makes it a unique identifier — two games can
    legitimately quantize to the same three codes, which is fine for
    reconstruction and fatal for lookup.
    """

    codes: tuple[int, ...]

    def prefix_depth(self, other: SemanticId) -> int:
        """How many leading codes two addresses share.

        The similarity measure the whole explanation layer rests on. The
        tie-break code is excluded — sharing it means nothing, since it is an
        arbitrary counter rather than anything semantic.
        """
        depth = 0
        for a, b in zip(self.codes[:-1], other.codes[:-1], strict=False):
            if a != b:
                break
            depth += 1
        return depth

    def __str__(self) -> str:
        return "(" + ", ".join(str(c) for c in self.codes) + ")"


@dataclass(frozen=True, slots=True)
class Ranked:
    """One lane's ranked recommendation for one user.

    Carries its own latency, so a lane's timing can never be reported next to
    another lane's items — the mistake that makes a latency claim meaningless.
    """

    lane: Lane
    item_ids: tuple[int, ...]
    scores: tuple[float, ...] = ()
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.scores and len(self.scores) != len(self.item_ids):
            raise ValueError(
                f"{self.lane}: {len(self.scores)} scores for {len(self.item_ids)} items"
            )


@dataclass(frozen=True, slots=True)
class Evidence:
    """The only information the explainer is allowed to see.

    Any claim in an explanation not traceable to a field here is a failure, not
    a style problem. `driver_titles` is what turns "because you like action
    games" (a template) into "shares a semantic family with Hollow Knight and
    Ori, both in your library" (grounded).
    """

    candidate_title: str
    candidate_genres: tuple[str, ...] = ()
    candidate_snippet: str = ""
    library_titles: tuple[str, ...] = ()
    driver_titles: tuple[str, ...] = ()
    shared_prefix_depth: int = 0
    cluster_size: int = 0
    lane: Lane = Lane.POPULARITY
    rank: int = 0
    rag_snippets: tuple[tuple[str, str], ...] = field(default=())

    @property
    def is_personalized(self) -> bool:
        """Whether this recommendation had a personal reason at all.

        The popularity floor is popular for *everyone*. Requiring it to name a
        driver would force it to manufacture exactly the kind of template the
        evidence contract exists to ban — so the explainer may name a driver
        only when this is True, and must when it is.
        """
        return bool(self.driver_titles) and self.shared_prefix_depth > 0

    def violations(self) -> list[str]:
        """Internal inconsistencies in the payload itself.

        Catches a payload that could only produce an ungrounded explanation,
        before any text is generated.
        """
        problems: list[str] = []
        if self.shared_prefix_depth > 0 and not self.driver_titles:
            problems.append("claims a shared prefix but names no library game that drove it")
        if self.driver_titles and self.shared_prefix_depth == 0:
            problems.append("names a driver but records no shared prefix")
        if unknown := set(self.driver_titles) - set(self.library_titles):
            problems.append(f"cites games not in the library: {sorted(unknown)}")
        return problems
