"""The evidence contract (spec §6) — the only thing the explainer may read.

This is a *contract*, not a prompt. The rules it encodes:

  R1  Any claim in an explanation that is not supported by a field here is a
      failure, not a stylistic issue.
  R2  The explanation must name WHICH library item drove the recommendation.
      "Because you like action games" is a template; "shares a semantic family
      with Hollow Knight and Ori, both in your library" is grounded.
  R3  The evidence renders as chips under the card, so a user can audit it.

Two methods make claims C6 measurable rather than aspirational:

  `claim_surface()` flattens the payload into the exact set of atomic facts a
  faithfulness judge is allowed to accept. Anything outside it is a hallucination
  by definition — which turns "is this explanation faithful?" into set membership.

  `with_candidate()` produces the counterfactual payload: same user, different
  item. If the explanation barely changes when this is swapped in, the explainer
  is a template. That is the sharpest test in the spec and the one most systems
  fail, so the contract itself makes it one call.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from recsys.contracts.enums import LaneId


@dataclass(frozen=True, slots=True)
class LibraryEntry:
    """One game already in the user's library — the 'played' signal."""

    item_id: str
    title: str
    genre: str = ""
    platform: str = ""

    def as_fact(self) -> str:
        bits = [b for b in (self.genre, self.platform) if b]
        return f"{self.title}" + (f" ({', '.join(bits)})" if bits else "")


@dataclass(frozen=True, slots=True)
class CandidateFacts:
    """Ground truth about the recommended item, straight from the catalog."""

    item_id: str
    title: str
    genre: str = ""
    platform: str = ""
    description_snippet: str = ""

    def as_facts(self) -> dict[str, str]:
        out = {"candidate_title": self.title}
        if self.genre:
            out["candidate_genre"] = self.genre
        if self.platform:
            out["candidate_platform"] = self.platform
        if self.description_snippet:
            out["candidate_description"] = self.description_snippet
        return out


@dataclass(frozen=True, slots=True)
class SidRelationship:
    """Why the *hierarchy* connects this candidate to this user.

    This is the field an item-ID model structurally cannot produce: shared
    ancestry in a learned semantic hierarchy. It is the connective tissue
    between the representation claim (C1/C3) and the product claim (C6).
    """

    candidate_sid: tuple[int, ...] = ()
    shared_prefix_depth: int = 0
    #: Library titles that share `shared_prefix_depth` leading codes with the
    #: candidate. R2 is satisfied only when this is non-empty.
    matched_library_titles: tuple[str, ...] = ()
    #: What else lives under that prefix — the cluster's character, e.g.
    #: "metroidvania / hand-drawn 2D platformers".
    cluster_summary: str = ""
    cluster_size: int = 0

    @property
    def sid_text(self) -> str:
        return "·".join(str(c) for c in self.candidate_sid) if self.candidate_sid else ""

    @property
    def prefix_text(self) -> str:
        d = self.shared_prefix_depth
        return "·".join(str(c) for c in self.candidate_sid[:d]) if d else ""

    def as_facts(self) -> dict[str, str]:
        if not self.shared_prefix_depth:
            return {}
        out = {
            "sid_shared_prefix": self.prefix_text,
            "sid_shared_depth": str(self.shared_prefix_depth),
            "sid_matched_library_items": ", ".join(self.matched_library_titles),
        }
        if self.cluster_summary:
            out["sid_cluster_contains"] = self.cluster_summary
        if self.cluster_size:
            out["sid_cluster_size"] = str(self.cluster_size)
        return out


@dataclass(frozen=True, slots=True)
class LaneSignal:
    """Which model surfaced this item, at what rank and score."""

    lane: LaneId
    rank: int
    score: float

    def as_facts(self) -> dict[str, str]:
        return {
            "lane": self.lane.label,
            "lane_rank": str(self.rank),
            "lane_score": f"{self.score:.4f}",
        }


@dataclass(frozen=True, slots=True)
class RagSnippet:
    """Tier-1 live evidence (spec §7): a quoted snippet with its source."""

    source: str
    snippet: str
    url: str = ""

    def as_fact(self) -> str:
        return f"{self.source}: {self.snippet}"


@dataclass(frozen=True, slots=True)
class EvidencePayload:
    """Everything the explainer is allowed to see. Nothing else is admissible."""

    candidate: CandidateFacts
    lane_signal: LaneSignal
    user_library: tuple[LibraryEntry, ...] = ()
    sid_relationship: SidRelationship = field(default_factory=SidRelationship)
    rag_evidence: tuple[RagSnippet, ...] = ()

    # -- R1 support: the admissible fact set ---------------------------------
    def claim_surface(self) -> dict[str, str]:
        """Flatten to the atomic facts a faithfulness judge may accept.

        A claim in an explanation is faithful iff it is entailed by one of these
        values. Keys are stable so the judge's per-field support rate is
        comparable across runs.
        """
        facts: dict[str, str] = {}
        facts.update(self.candidate.as_facts())
        facts.update(self.sid_relationship.as_facts())
        facts.update(self.lane_signal.as_facts())
        if self.user_library:
            facts["user_library"] = "; ".join(e.as_fact() for e in self.user_library)
        for i, snip in enumerate(self.rag_evidence):
            facts[f"rag_{i}"] = snip.as_fact()
        return facts

    # -- R2 support: is this payload groundable at all? -----------------------
    @property
    def is_personalized(self) -> bool:
        """True iff the explainer may name a specific library item as the driver.

        R2 says a grounded explanation must name WHICH library item drove the
        recommendation. But some recommendations honestly have no such driver —
        the popularity floor is popular for everyone, and a cold-start user has
        no library at all. Forcing a name there would manufacture exactly the
        template R2 exists to ban.

        So R2 is enforced as: an explanation may name a library item *only when
        this is True*, and when it is True it *must*. The explainer branches on
        it; `violations()` catches payloads that are internally inconsistent.
        """
        return bool(self.sid_relationship.matched_library_titles)

    def violations(self) -> list[str]:
        """Contract breaches that make a *faithful* explanation impossible.

        Checked before generation. An explainer handed a violating payload is
        forced to invent, so we surface the defect rather than blaming the LLM.
        """
        bad: list[str] = []
        rel = self.sid_relationship

        if not self.candidate.title:
            bad.append("candidate has no title")

        # Claims a hierarchy link but won't say to what — the unnameable "because
        # you like action games" case R2 exists to ban.
        if rel.shared_prefix_depth and not rel.matched_library_titles:
            bad.append(
                f"R2: claims a shared prefix of depth {rel.shared_prefix_depth} but names "
                f"no library item — the explanation could only be a template"
            )
        # Names a driver with no structural basis for the link.
        if rel.matched_library_titles and not rel.shared_prefix_depth:
            bad.append("R2: names library drivers but reports shared_prefix_depth=0")
        # Cites a game the user never played.
        unknown = set(rel.matched_library_titles) - {e.title for e in self.user_library}
        if unknown:
            bad.append(f"R2: matched titles are not in the library: {sorted(unknown)}")

        return bad

    @property
    def is_groundable(self) -> bool:
        return not self.violations()

    # -- R3 support: what the UI renders under the card -----------------------
    def chips(self) -> list[tuple[str, str]]:
        """(kind, text) pairs for the evidence strip. Kind drives the chip style."""
        out: list[tuple[str, str]] = []
        if self.candidate.genre:
            out.append(("genre", self.candidate.genre))
        if self.candidate.platform:
            out.append(("platform", self.candidate.platform))
        rel = self.sid_relationship
        if rel.sid_text:
            out.append(("sid", rel.sid_text))
        if rel.shared_prefix_depth:
            out.append(("prefix", f"L{rel.shared_prefix_depth} match · {rel.prefix_text}"))
        for title in rel.matched_library_titles:
            out.append(("library", title))
        for snip in self.rag_evidence:
            out.append(("rag", snip.source))
        return out

    # -- C6 counterfactual test ----------------------------------------------
    def with_candidate(
        self, candidate: CandidateFacts, sid_relationship: SidRelationship | None = None
    ) -> EvidencePayload:
        """Same user, different item — the counterfactual-sensitivity probe."""
        return replace(
            self,
            candidate=candidate,
            sid_relationship=sid_relationship or SidRelationship(),
            rag_evidence=(),
        )


@dataclass(frozen=True, slots=True)
class Explanation:
    """A generated 'why', bound to the evidence it was generated from.

    The pair travels together on purpose: an explanation detached from its
    payload cannot be audited, and auditing it is the whole point of C6.
    """

    text: str
    evidence: EvidencePayload
    #: Filled in by the faithfulness judge; None until evaluated.
    supported_claims: int | None = None
    total_claims: int | None = None

    @property
    def faithfulness(self) -> float | None:
        if not self.total_claims:
            return None
        return (self.supported_claims or 0) / self.total_claims
