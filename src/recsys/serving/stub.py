"""A synthetic `RecommenderService` — the UI's development backend.

Why this exists. The UI is being built before stages 01–06 have run. Without a
stub the UI would be written against whatever half-built engine happened to
exist that week, and rewritten each time a stage landed. With it, the UI is
written against the Protocol once, and every real backend drops in behind it.

What makes it a *useful* stub rather than a mock:

  * The fake catalog has **genre-clustered semantic IDs** — items in the same
    subgenre share a (L0, L1) prefix. So the evidence contract, the prefix-match
    chips and the shared-ancestry explanation are all genuinely exercised, not
    faked with placeholder strings.
  * The three lanes score by **different mechanisms** (prefix overlap / a dense
    dot product / raw popularity), so the side-by-side comparison shows real
    disagreement and the UI's lane-diffing gets tested.
  * `intent()` actually reads the text. The stub must pass the same conformance
    suite as the real engine, including the test that catches v1's defect of
    accepting the user's message and discarding it.

What it is NOT: any evidence about the research claims. `health()` says so in a
warning, and the UI renders that warning, so a stub can never be demoed as real.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from recsys.contracts import (
    ArtifactStamp,
    CandidateFacts,
    Dataset,
    EvidencePayload,
    Explanation,
    Facets,
    FeedbackEvent,
    Flow,
    LaneId,
    LaneResult,
    LaneSignal,
    LibraryEntry,
    RecItem,
    RecResponse,
    ServiceHealth,
    SidRelationship,
    Verdict,
)

# ---------------------------------------------------------------------------
# The synthetic catalog
# ---------------------------------------------------------------------------

#: genre -> (L0 code, [(subgenre, L1 code, tag words)])
_TAXONOMY: dict[str, tuple[int, list[tuple[str, int, str]]]] = {
    "Metroidvania": (
        10,
        [
            ("hand-drawn explorer", 3, "exploration atmospheric hand-drawn platformer challenging"),
            ("action platformer", 7, "combat precise platformer difficult boss"),
        ],
    ),
    "Farming Sim": (
        14,
        [
            ("cozy farm life", 2, "relaxing farming cozy life sim crafting"),
            ("village builder", 9, "building village management relaxing crafting"),
        ],
    ),
    "FPS": (
        21,
        [
            ("competitive shooter", 1, "competitive brutal fast multiplayer shooter"),
            ("military shooter", 5, "military tactical realistic shooter campaign"),
        ],
    ),
    "CRPG": (
        27,
        [
            ("party-based rpg", 4, "story party tactical rpg choices narrative"),
            ("open world rpg", 8, "open world exploration story rpg quest"),
        ],
    ),
    "Roguelike": (
        33,
        [
            ("run-based action", 2, "roguelike runs procedural challenging replayable"),
            ("deckbuilder", 6, "deckbuilder cards strategy roguelike turn-based"),
        ],
    ),
    "Racing": (
        41,
        [
            ("arcade racer", 3, "racing arcade cars fast fun"),
            ("sim racer", 8, "racing simulation realistic cars competitive"),
        ],
    ),
    "Strategy": (
        48,
        [
            ("4x grand strategy", 1, "strategy empire turn-based management complex"),
            ("real-time tactics", 5, "tactics real-time strategy squad military"),
        ],
    ),
    "Horror": (
        55,
        [
            ("survival horror", 2, "horror survival atmospheric scary tense"),
            ("psychological horror", 7, "horror psychological narrative atmospheric story"),
        ],
    ),
    "Puzzle": (
        62,
        [
            ("physics puzzler", 4, "puzzle physics relaxing clever short"),
            ("narrative puzzle", 9, "puzzle story narrative atmospheric short"),
        ],
    ),
    "Fighting": (
        70,
        [
            ("2d fighter", 3, "fighting competitive combos multiplayer skill"),
            ("platform fighter", 6, "fighting party multiplayer fun competitive"),
        ],
    ),
    "Sports": (
        77,
        [
            ("team sports", 2, "sports team multiplayer seasonal competitive"),
            ("extreme sports", 8, "sports extreme arcade tricks fun"),
        ],
    ),
    "Co-op Adventure": (
        84,
        [
            ("couch co-op", 1, "co-op couch multiplayer fun short party"),
            ("online co-op", 6, "co-op online multiplayer exploration adventure"),
        ],
    ),
}

_PLATFORMS = ("PC", "PlayStation", "Xbox", "Switch")

_ADJECTIVES = (
    "Eternal",
    "Shattered",
    "Crimson",
    "Hollow",
    "Verdant",
    "Iron",
    "Silent",
    "Radiant",
    "Frozen",
    "Neon",
    "Ashen",
    "Golden",
    "Wandering",
    "Forgotten",
)
_NOUNS = (
    "Kingdom",
    "Vale",
    "Circuit",
    "Harvest",
    "Protocol",
    "Descent",
    "Odyssey",
    "Hollow",
    "Frontier",
    "Requiem",
    "Bastion",
    "Drift",
    "Covenant",
    "Grove",
)


def _seed(text: str) -> int:
    """Deterministic per-string seed — the catalog must be identical every run."""
    return int.from_bytes(hashlib.sha1(text.encode()).digest()[:8], "big")


@dataclass(frozen=True, slots=True)
class _StubItem:
    idx: int
    item_id: str
    title: str
    genre: str
    subgenre: str
    platform: str
    popularity: int
    sid: tuple[int, ...]
    tags: frozenset[str]
    description: str
    is_day_zero: bool = False

    @property
    def text_blob(self) -> str:
        return f"{self.title} {self.genre} {self.subgenre} {' '.join(sorted(self.tags))}".lower()

    def vector(self) -> list[float]:
        """A stand-in dense embedding — stable, and correlated with the tags so
        the SASRec lane disagrees with the SID lane for *structured* reasons."""
        rnd = _seed(self.item_id)
        base = [((rnd >> (i * 5)) % 100) / 100.0 for i in range(8)]
        for tag in sorted(self.tags):
            h = _seed(tag)
            base[h % 8] += 0.6
        norm = sum(v * v for v in base) ** 0.5 or 1.0
        return [v / norm for v in base]


def _build_catalog(n_per_subgenre: int = 11) -> list[_StubItem]:
    items: list[_StubItem] = []
    idx = 0
    for genre, (l0, subs) in _TAXONOMY.items():
        for subgenre, l1, tagstr in subs:
            tags = frozenset(tagstr.split())
            for j in range(n_per_subgenre):
                key = f"{genre}|{subgenre}|{j}"
                s = _seed(key)
                title = f"{_ADJECTIVES[s % len(_ADJECTIVES)]} {_NOUNS[(s >> 8) % len(_NOUNS)]}" + (
                    f" {(j % 3) + 2}" if j % 3 else ""
                )
                items.append(
                    _StubItem(
                        idx=idx,
                        item_id=f"STUB{idx:05d}",
                        title=title,
                        genre=genre,
                        subgenre=subgenre,
                        platform=_PLATFORMS[(s >> 16) % len(_PLATFORMS)],
                        popularity=int(2000 / (1 + (s >> 24) % 40)),
                        # L2 splits the subgenre; L3 is the collision breaker,
                        # exactly the 3-levels-plus-uniquifier shape of the real SIDs.
                        sid=(l0, l1, (s >> 32) % 256, j % 4),
                        tags=tags,
                        description=(
                            f"A {subgenre} experience. Players highlight its "
                            f"{sorted(tags)[0]} and {sorted(tags)[-1]} qualities."
                        ),
                    )
                )
                idx += 1
    return items


def _prefix_depth(a: Sequence[int], b: Sequence[int]) -> int:
    """How many leading semantic-ID codes two items share. The whole explanation
    layer rests on this one number."""
    d = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        d += 1
    return d


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------


@dataclass
class StubService:
    """Implements `RecommenderService` over the synthetic catalog above."""

    dataset: Dataset = Dataset.AMAZON
    _items: list[_StubItem] = field(default_factory=_build_catalog)
    _feedback: list[FeedbackEvent] = field(default_factory=list)

    # -- catalog surfaces -----------------------------------------------------

    def item(self, idx: int) -> RecItem:
        return self._to_rec(self._items[idx], score=0.0, rank=0)

    def facets(self) -> Facets:
        return Facets(
            genres=tuple(_TAXONOMY),
            platforms=_PLATFORMS,
            genres_are_native=False,
            max_genre_picks=3,
        )

    def browse(
        self,
        genres: Sequence[str] = (),
        platforms: Sequence[str] = (),
        limit: int = 12,
        offset: int = 0,
    ) -> list[RecItem]:
        pool = [
            it
            for it in self._items
            if (not genres or it.genre in genres) and (not platforms or it.platform in platforms)
        ]
        pool.sort(key=lambda it: (-it.popularity, it.idx))
        return [self._to_rec(it, 0.0, 0) for it in pool[offset : offset + limit]]

    def search_titles(self, query: str, limit: int = 10) -> list[RecItem]:
        q = query.lower().strip()
        if not q:
            return []
        hits = [it for it in self._items if q in it.title.lower()]
        hits.sort(key=lambda it: (-it.popularity, it.idx))
        return [self._to_rec(it, 0.0, 0) for it in hits[:limit]]

    # -- flow 1 · cold start (C4) ---------------------------------------------

    def cold_start(
        self,
        genres: Sequence[str],
        platforms: Sequence[str] = (),
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        t0 = time.perf_counter()
        picked = set(genres)
        pool = [
            it
            for it in self._items
            if (not picked or it.genre in picked) and (not platforms or it.platform in platforms)
        ]
        retrieval_ms = (time.perf_counter() - t0) * 1000
        scored = {it.idx: it.popularity / 2000 for it in pool}
        return self._respond(
            Flow.COLD_START,
            pool,
            scored,
            history=[],
            k=k,
            lanes=lanes,
            retrieval_ms=retrieval_ms,
            source=f"genre facets: {', '.join(genres) or 'all'}",
        )

    # -- flow 2 · sequential (C1) ---------------------------------------------

    def sequential(
        self,
        history: Sequence[int],
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        t0 = time.perf_counter()
        owned = set(history)
        pool = [it for it in self._items if it.idx not in owned]
        retrieval_ms = (time.perf_counter() - t0) * 1000
        scored = {it.idx: 0.0 for it in pool}
        return self._respond(
            Flow.SEQUENTIAL,
            pool,
            scored,
            history=list(history),
            k=k,
            lanes=lanes,
            retrieval_ms=retrieval_ms,
            source="full catalog (generative retrieval enumerates nothing)",
        )

    # -- flow 3 · intent (C5) -------------------------------------------------

    def intent(
        self,
        text: str,
        history: Sequence[int] = (),
        k: int = 10,
        lanes: Sequence[LaneId] | None = None,
    ) -> RecResponse:
        t0 = time.perf_counter()
        owned = set(history)
        terms = [w for w in text.lower().replace(",", " ").split() if len(w) > 2]
        pool = [it for it in self._items if it.idx not in owned]
        scored: dict[int, float] = {}
        for it in pool:
            blob = it.text_blob
            hits = sum(1 for t in terms if t in blob)
            scored[it.idx] = hits / (len(terms) or 1)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        return self._respond(
            Flow.INTENT,
            pool,
            scored,
            history=list(history),
            k=k,
            lanes=lanes,
            retrieval_ms=retrieval_ms,
            source="intent-conditioned generation",
            query=text,
        )

    def refine(
        self,
        text: str,
        previous: RecResponse,
        history: Sequence[int] = (),
        k: int = 10,
    ) -> RecResponse:
        """Carry the previous query forward rather than filtering its results —
        filtering can only remove items, so it can never satisfy 'co-op instead'."""
        combined = f"{previous.query} {text}".strip()
        resp = self.intent(combined, history, k=k)
        return RecResponse(
            flow=resp.flow,
            dataset=resp.dataset,
            lanes=resp.lanes,
            candidates_considered=resp.candidates_considered,
            retrieval_ms=resp.retrieval_ms,
            source=f"refined: {previous.query!r} + {text!r}",
            query=combined,
        )

    # -- explanation (C6) -----------------------------------------------------

    def explain(self, item: RecItem, history: Sequence[int] = ()) -> Explanation:
        payload = item.evidence or self._evidence(
            self._items[item.idx], list(history), LaneId.RETRIEVAL, item.rank, item.score
        )
        return Explanation(text=self._render(payload), evidence=payload)

    # -- day-zero ingestion (C3 / spec §7 tier 2) -----------------------------

    def ingest_live_item(self, title: str) -> RecItem:
        """Stand-in for: fetch description -> embed -> FROZEN RQ-VAE -> SID -> trie.

        The stub quantizes by hashing, but the *shape* is the real one: no
        retraining, no new parameters, and the item is recommendable immediately.
        """
        s = _seed(title)
        genre = list(_TAXONOMY)[s % len(_TAXONOMY)]
        l0, subs = _TAXONOMY[genre]
        subgenre, l1, tagstr = subs[(s >> 8) % len(subs)]
        new = _StubItem(
            idx=len(self._items),
            item_id=f"LIVE{len(self._items):05d}",
            title=title,
            genre=genre,
            subgenre=subgenre,
            platform=_PLATFORMS[(s >> 16) % len(_PLATFORMS)],
            popularity=0,  # zero interactions, by definition
            sid=(l0, l1, (s >> 32) % 256, 0),
            tags=frozenset(tagstr.split()),
            description=f"Ingested live. Quantized by the frozen RQ-VAE into {genre}.",
            is_day_zero=True,
        )
        self._items.append(new)
        return self._to_rec(new, score=0.0, rank=0)

    # -- feedback -------------------------------------------------------------

    def log_feedback(self, event: FeedbackEvent) -> None:
        self._feedback.append(event)

    def accept_rates(self) -> dict[LaneId, tuple[int, int]]:
        out: dict[LaneId, tuple[int, int]] = {}
        for ev in self._feedback:
            acc, tot = out.get(ev.lane, (0, 0))
            out[ev.lane] = (acc + (ev.verdict == Verdict.ACCEPT), tot + 1)
        return out

    # -- audit ----------------------------------------------------------------

    def health(self) -> ServiceHealth:
        return ServiceHealth(
            backend="StubService (synthetic)",
            dataset=self.dataset,
            catalog_size=len(self._items),
            device="cpu",
            lanes=dict.fromkeys(
                (LaneId.SID_LLM, LaneId.SASREC, LaneId.POPULARITY, LaneId.RETRIEVAL), "ready"
            ),
            artifacts=(ArtifactStamp("synthetic catalog", "<in-memory>", True, detail="no files"),),
            warnings=(
                "SYNTHETIC BACKEND — this catalog is generated, not learned. "
                "Nothing on screen is evidence for any claim in the problem statement.",
            ),
        )

    # -- internals ------------------------------------------------------------

    def _respond(
        self,
        flow: Flow,
        pool: list[_StubItem],
        base_score: dict[int, float],
        history: list[int],
        k: int,
        lanes: Sequence[LaneId] | None,
        retrieval_ms: float,
        source: str,
        query: str = "",
    ) -> RecResponse:
        wanted = list(lanes) if lanes else [LaneId.SID_LLM, LaneId.SASREC, LaneId.POPULARITY]
        hist_items = [self._items[i] for i in history]
        results: list[LaneResult] = []

        for lane_id in wanted:
            t0 = time.perf_counter()
            if (
                lane_id in (LaneId.SID_LLM, LaneId.SASREC)
                and not hist_items
                and flow != (Flow.COLD_START)
            ):
                results.append(
                    LaneResult(
                        lane=lane_id,
                        items=(),
                        unavailable_reason="no history to condition on",
                    )
                )
                continue

            ranked = sorted(
                pool, key=lambda it: -self._lane_score(lane_id, it, hist_items, base_score)
            )[:k]
            items = tuple(
                self._to_rec(
                    it,
                    score=self._lane_score(lane_id, it, hist_items, base_score),
                    rank=r,
                    evidence=self._evidence(
                        it,
                        history,
                        lane_id,
                        r,
                        self._lane_score(lane_id, it, hist_items, base_score),
                    ),
                )
                for r, it in enumerate(ranked, 1)
            )
            results.append(
                LaneResult(lane=lane_id, items=items, latency_ms=(time.perf_counter() - t0) * 1000)
            )

        return RecResponse(
            flow=flow,
            dataset=self.dataset,
            lanes=tuple(results),
            candidates_considered=len(pool),
            retrieval_ms=retrieval_ms,
            source=source,
            query=query,
        )

    def _lane_score(
        self,
        lane: LaneId,
        it: _StubItem,
        history: list[_StubItem],
        base: dict[int, float],
    ) -> float:
        b = base.get(it.idx, 0.0)
        if lane is LaneId.POPULARITY:
            return b * 0.2 + it.popularity / 2000
        if lane is LaneId.SID_LLM:
            # Shared ancestry in the hierarchy, weighted quadratically by depth.
            depth = max((_prefix_depth(it.sid, h.sid) for h in history), default=0)
            return b * 2.0 + (depth**2) / 16 + it.popularity / 20000
        if lane is LaneId.SASREC:
            # A dense dot product over the stand-in embeddings — a different
            # mechanism, so the lanes genuinely disagree.
            if not history:
                return b * 2.0 + it.popularity / 4000
            v = it.vector()
            sim = max(sum(a * c for a, c in zip(v, h.vector(), strict=True)) for h in history)
            return b * 2.0 + sim + it.popularity / 20000
        return b + it.popularity / 4000

    def _evidence(
        self,
        it: _StubItem,
        history: Sequence[int],
        lane: LaneId,
        rank: int,
        score: float,
    ) -> EvidencePayload:
        hist = [self._items[i] for i in history]
        library = tuple(LibraryEntry(h.item_id, h.title, h.genre, h.platform) for h in hist)
        depth = max((_prefix_depth(it.sid, h.sid) for h in hist), default=0)
        drivers = (
            tuple(h.title for h in hist if _prefix_depth(it.sid, h.sid) == depth) if depth else ()
        )
        # The popularity floor has no personal driver; claiming one would be the
        # template the evidence contract exists to ban.
        if lane is LaneId.POPULARITY:
            depth, drivers = 0, ()
        rel = SidRelationship(
            candidate_sid=it.sid,
            shared_prefix_depth=depth,
            matched_library_titles=drivers,
            cluster_summary=it.subgenre,
            cluster_size=sum(
                1 for o in self._items if _prefix_depth(o.sid, it.sid) >= max(depth, 1)
            ),
        )
        return EvidencePayload(
            candidate=CandidateFacts(it.item_id, it.title, it.genre, it.platform, it.description),
            lane_signal=LaneSignal(lane, rank, score),
            user_library=library,
            sid_relationship=rel,
        )

    @staticmethod
    def _render(p: EvidencePayload) -> str:
        """A template, deliberately — the real explainer is an LLM (stage E).

        It still branches on `is_personalized`, so the UI exercises both the
        grounded and the honestly-unpersonalized rendering paths.
        """
        c, rel = p.candidate, p.sid_relationship
        if p.is_personalized:
            drivers = " and ".join(rel.matched_library_titles[:2])
            return (
                f"{c.title} shares the first {rel.shared_prefix_depth} semantic-ID codes "
                f"({rel.prefix_text}) with {drivers} in your library — a cluster of "
                f"{rel.cluster_size} {rel.cluster_summary} titles."
            )
        return (
            f"{c.title} is surfaced by {p.lane_signal.lane.label} at rank "
            f"{p.lane_signal.rank}. No item in your library shares its semantic-ID "
            f"prefix, so this is not a personalised pick."
        )

    def _to_rec(
        self,
        it: _StubItem,
        score: float,
        rank: int,
        evidence: EvidencePayload | None = None,
    ) -> RecItem:
        return RecItem(
            idx=it.idx,
            item_id=it.item_id,
            title=it.title,
            score=round(score, 4),
            rank=rank,
            sid=it.sid,
            genre=it.genre,
            platform=it.platform,
            popularity=it.popularity,
            is_day_zero=it.is_day_zero,
            evidence=evidence,
            explanation=Explanation(self._render(evidence), evidence) if evidence else None,
        )
