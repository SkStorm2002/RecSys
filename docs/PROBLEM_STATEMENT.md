# Problem Statement v2 — A Generative Game Recommender That Explains Itself

**Supersedes:** the original statement behind `BUILD_NOTES.md` (2026-08-03).
**Status:** target specification. Nothing here is measured yet; every number below is a
slot waiting for a result.

---

## 0 · The statement in one sentence

**An LLM that recommends a game by *generating* it — emitting four semantic-ID tokens rather
than scoring a candidate list — that works from the user's very first click, understands what
they ask for in plain language, and explains every recommendation from evidence you can audit.**

The comparison throughout is against an item-ID SASRec baseline and a popularity floor, on
**two datasets** (Amazon Reviews 2023 Video Games, and Steam), under an identical protocol.

---

## 1 · What changed from v1, and why

The v1 build was structurally sound and honest about its limits. Three things were mislabeled
or under-built relative to what the project was actually for.

| v1 said | reality | v2 does |
|---|---|---|
| "Two lanes: baseline vs SASRec" | **Both lanes were SASRec.** The variable was item-ID vs semantic-ID representation, not architecture | **SID-LLM is the primary recommender.** It is compared to item-ID SASRec (baseline) and popularity (floor) |
| "Chat lane = LLM recommender" | `SidLlmChat.reply()` accepted the user's message and **discarded it**. Free-text understanding came from bge-small, not the LLM | An **intent-conditioned SFT task** makes the LLM read text. One model serves all three flows |
| "Explains why this game" | 41 lines of semantic-ID prefix overlap. No LLM, no evaluation | A **grounded explainer** with an evidence contract and a faithfulness metric |
| Chat produced 5 sampled generations | Sampling is not ranking. The lane could not appear in a results table | **Trie-constrained beam search**, width 20 → a genuine ranked top-10 |
| Non-game items hidden at display time | The RQ-VAE, both rankers and the LLM were all *trained* on a catalog that was ~43% mice, headsets and cables | **Games-only filter at stage 01.** Full cascade, all artifacts rebuilt |

The through-line: v1 measured the *representation* question well and the *product* question not
at all. v2 keeps the representation rigour and makes the product claim measurable.

---

## 2 · The system, as a user meets it

```
login
  └─ pick up to 3 genres                     ← no history exists yet
       └─ COLD START recommendations          [claim C4]
            └─ add games to library           ← library = "played"
                 └─ SEQUENTIAL recommendations, two lanes
                      │   SID-LLM (primary)  ·  item-ID SASRec (baseline)
                      │   every card carries a "why"        [claim C6]
                      └─ free-text: "open world story mode"
                           └─ INTENT recommendations         [claim C5]
```

Three entry points, **one model** behind all three. That unification is itself a claim: a
generative recommender over semantic IDs can absorb cold start, sequence continuation and
free-text intent as three prompt shapes over the same token language, where v1 needed three
separate mechanisms (facet centroids, SASRec scoring, a sentence encoder).

The catalog contains **games only**. No peripherals, no cases, no decals.

---

## 3 · Claims

Each claim states the metric that would confirm it and the result that would kill it. A claim
without a kill condition is marketing.

### C1 — Generative retrieval is competitive with item-ID ranking

Recall@10, NDCG@10, MRR@10, **full catalog** (not sampled negatives), both datasets.

- **Confirmed if** SID-LLM ≥ baseline on NDCG@10 on both datasets.
- **Killed if** SID-LLM trails baseline after the full supervision fix (§5). Report it and say so.

### C2 — Generative retrieval is constant-time in catalog size

Latency measured against catalog size (11,667 Steam items → 26,334 Amazon items → a synthetic
100k catalog).

- Baseline is O(N): a matmul over every item embedding.
- SID-LLM is O(beam × 4 decode steps), **independent of N** — it never enumerates candidates.
- **This is the claim v1 accidentally buried.** v1 reported semantic SASRec needing ~27 s to
  rank the full catalog, and framed the retrieval funnel as a necessity. Generative retrieval
  removes the funnel entirely.
- **Killed if** the measured curve slopes with N.

### C3 — Semantic IDs give **day-zero item** cold start

The claim item-ID models structurally cannot contest.

**Protocol:** hold out a set of items with **zero interactions in training**. After training
completes, inject them: content text → embedding → frozen RQ-VAE → semantic ID. No retraining,
no new parameters. Measure Recall@10 on held-out interactions involving those items.

- Baseline scores at the random floor by construction: a never-seen item has a randomly
  initialised embedding.
- **Killed if** SID-LLM recall on day-zero items ≈ random floor.

### C4 — Semantic IDs give **new-user** cold start

Users with genre facets only, no history. Metrics: NDCG@10 against their actual first
interaction, plus genre-precision@10 (fraction of recommendations matching a chosen genre).

Steam supplies 22 real genres. Amazon requires the inferred-genre sidecar; report the two
separately and expect Steam to be the cleaner number.

### C5 — The LLM conditions on free-text intent

New SFT task: `history SIDs + intent text → SID`. Evaluated against the v1 encoder-only
`describe()` path as the comparison arm.

- **Intent NDCG@10**: held-out (history, next-item) pairs where the intent string is generated
  from the *target's* attributes, then verified not to leak the title.
- **Attribute precision@10**: does "open world story mode" return open-world narrative games?
  Scored against attribute labels, cross-checked by LLM-as-judge on a 200-item sample.
- **Killed if** the encoder-only arm matches or beats it.

### C6 — Explanations are faithful, not decorative

- **Faithfulness**: every factual claim in the explanation traceable to a field in the evidence
  payload. LLM-as-judge, plus human rating on n=100.
- **Counterfactual sensitivity**: swap the evidence for a different candidate. If the explanation
  barely changes, it is not grounded — it is a template. This is the sharpest test and the one
  most systems fail.
- **Killed if** counterfactual sensitivity is low.

### C7 — The method's supervision requirement is characterised

From the synthetic scaling study (§7). Curve of accuracy vs examples-per-item, with both real
datasets located on it. This is what turns v1's central weakness ("the model saw each item
0.72 times") into a finding.

### The ablation that decides whether "semantic" means anything

**Semantic IDs vs random hierarchical IDs, identical capacity, identical everything else.**

If a random 3-level code with the same token budget performs equally, then the result is about
*tokenization and vocabulary compression*, not about meaning — and C3/C4 evaporate, because a
random ID cannot be assigned to a new item from content. This ablation is mandatory and its
result is reported whichever way it lands.

---

## 4 · Datasets — both, in parallel

| | Amazon Reviews 2023 · Video Games | Steam (Kang & McAuley) |
|---|---|---|
| interaction semantics | wrote a review on a product page | purchased / played / reviewed |
| items (post-filter) | ~26,334 games | ~11,667 |
| sequences | ~89,756 | ~158,091 |
| interactions | ~900k pre-filter | ~2.05M |
| mean sequence length | ~5.0 | ~13 |
| genres | **inferred** (zero-shot + title rules) | **native, 22** |
| non-game contamination | severe pre-filter (~43%) | none |
| role | breadth, long tail, harder | fidelity to the product story |

**Why both.** Amazon has a longer tail and a richer text field, which is what semantic IDs are
supposed to exploit. Steam matches the product statement literally — "the user added this game
to their library, meaning they played it" is what Steam records and what Amazon only proxies.
Reporting both is also the cheapest defence against a single-dataset artifact.

**Shared protocol, enforced identically on both:**
- 5-core filter on users and items
- consecutive-repeat deduplication
- chronological sort, leave-one-out split (`s[:-2]` train, `s[-2]` val, `s[-1]` test)
- max sequence length 50 (Steam) / 100 (Amazon)
- day-zero item holdout carved out **before** any embedding is computed (C3)
- one shared seed; identical negatives where negatives are used

---

## 5 · Everything that was cropped, and what replaces it

This section is the operative part of the revamp. Nothing on the right is optional.

| stage | cropped in v1 | v2 |
|---|---|---|
| 01 prep | non-games hidden at display only | games-only filter **at prep**, full cascade, both datasets |
| 02 embed | mean text 1,180 chars, 67.7% truncated, dominated by shipping boilerplate | **short canonical text**: `title + genre + platform + first 300 chars` |
| 03 RQ-VAE | one config (β=0.5, 256×3) | sweep β ∈ {0.25, 0.5, 1.0} × codebook {128, 256, 512} × levels {2, 3, 4}; **select on downstream NDCG@10, not reconstruction loss** |
| 04 baseline | d=64 L=2 vs d=256 L=4 — capacity-confounded | **capacity-matched** at d=256 L=4; report the 2×2 grid so the confound is visible and resolved |
| 06 LLM data | last item per sequence only; 50k cap (18.4% of available); 1 epoch → **0.72 examples per item** | **sliding windows** over every position, **no cap**, ≥3 epochs → **~12+ examples per item (≈50× more supervision from the same data)** |
| 06 LLM tasks | grounding, inverse grounding, next-item | **+ intent-conditioned** (`history + text → SID`), **+ cold-start** (`genres → SID`) |
| 06 decode | `do_sample`, 5 generations, unranked | **trie-constrained beam search**, width 20, ranked top-10 |
| explain | prefix overlap, unevaluated | grounded LLM explainer with an evidence contract (§6) |
| eval — ranking | Hit@10 only, 100/500 sampled negatives, n=2000 | **full catalog**; Recall@10, NDCG@10, MRR@10, Recall@20; + coverage, Gini, mean popularity rank |
| eval — chat | n=200, no CIs on some arms | n≥2000, bootstrap CIs on every reported number |
| eval — cold start | **not measured at all** | C3 and C4, both datasets |
| eval — retrieval | ablation queried with a synthetic sentence the app never uses; only the exact next item counted as relevant | query as the app queries (mean-history vector); graded relevance; 5k queries with CIs |
| eval — explanations | none | faithfulness + counterfactual sensitivity + human n=100 |

**The 50× supervision increase is the single highest-leverage item on this page.** Every
disappointing number in v1's chat evaluation is downstream of training on a fifth of a fifth of
the available examples for one epoch. No architectural change should be judged until this lands.

---

## 6 · The explanation layer

The point of the PoC. It gets an explicit contract rather than a prompt.

**Evidence payload** (the only thing the explainer may use):

```
user_library:      [(title, genre, platform), ...]
candidate:         title, genre, platform, description_snippet
sid_relationship:  shared prefix depth with library items,
                   what that prefix cluster contains
lane_signal:       rank, score, which lane surfaced it
rag_evidence:      [(source, snippet)] — optional, §7
```

**Rules:**
1. Any claim not supported by a payload field is a failure, not a stylistic issue.
2. The explanation must name **which** library item drove the recommendation. "Because you like
   action games" is a template; "shares a semantic family with Hollow Knight and Ori, both in
   your library" is grounded.
3. The evidence chips render under the card. A user can audit the reason.

The semantic-ID prefix is what makes this tractable: the model has a *structural* reason to
offer — shared ancestry in a learned hierarchy — that an item-ID model simply does not possess.
That is the connective tissue between the representation claim and the product claim, and it is
why the explanation layer belongs to this project specifically rather than being bolted onto any
recommender.

---

## 7 · Additions that make it current

### Internet RAG — two tiers

**Tier 1 · Evidence for explanations.** Live retrieval of reviews and coverage for the
recommended title, injected as `rag_evidence`. Turns "shares a semantic family with your
library" into "…and players consistently highlight its exploration loop."

**Tier 2 · Live day-zero item ingestion.** *This is the demo that proves the thesis.* The user
names a game released after the dataset cutoff — nothing from 2024–2026 exists in either corpus.
The system fetches its description, embeds it with the same encoder, runs it through the frozen
RQ-VAE, obtains a semantic ID, and places it in the hierarchy. It is immediately recommendable.

An item-ID model cannot do this at all: there is no embedding row for it and no interactions to
train one. C3 stops being a table row and becomes thirty seconds of live demo.

### Multi-turn refinement

"shorter", "less grindy", "co-op instead" — state carried across turns, re-generated rather than
re-filtered. Cheap to build once the intent task exists, and it demos far better than a static
list.

### Live metrics in the UI

Per-lane accept rate from the existing feedback log, on screen. A visible number during a
demo outperforms a paragraph of claims.

---

## 8 · Synthetic data — scope and the trap

Synthetic sequences are permitted for **one purpose only: measuring learnability.** They may
never produce a headline number.

**The trap:** if sequences are generated using genre coherence, content embeddings, or an LLM's
knowledge of game franchises, semantic structure has been written into the labels — and a
semantic-ID model then wins *by construction*. The experiment becomes unfalsifiable and any
competent reviewer will identify it immediately.

**Legitimate use 1 — the scaling curve.** Generate from a known latent process. Sweep
examples-per-item across {0.7, 2, 5, 20, 50}. Plot level-0 / level-1 / level-2 / exact accuracy.
Mark where each real dataset sits. Delivers C7 and reframes v1's central weakness as a
characterised property of the method.

**Legitimate use 2 — the alignment sweep.** Generate users whose latent preference correlates
with the content embedding by a controlled parameter α. At α=0, semantic IDs should give *zero*
lift; at α=1, maximum lift. Sweeping α turns the circularity into the measurement — you learn
how much content–behaviour alignment each real dataset actually has, which is the deepest thing
this project could say.

Everything synthetic is confined to its own clearly labelled section.

---

## 9 · Execution order

Cascade markers as in `BUILD_NOTES.md`: 🔴 full rebuild · 🟡 partial · 🟢 self-contained.

| phase | work | cascade |
|---|---|---|
| **A · Data** | Steam ingest; games-only Amazon prep; shared protocol; day-zero holdout carved out; canonical short text; re-embed both | 🔴 |
| **B · Semantic IDs** | RQ-VAE sweep on both datasets; select on downstream NDCG | 🔴 below |
| **C · Models** | capacity-matched baseline 2×2; SID-LLM with sliding windows + no cap + 3 epochs + intent task + cold-start task | 🟡 |
| **D · Decoding & eval** | trie beam search; full-catalog eval grid; cold-start protocols; CIs; the random-ID ablation | 🟢 |
| **E · Explanation** | evidence contract; grounded explainer; faithfulness + counterfactual eval | 🟢 |
| **F · RAG** | tier 1 explanations; tier 2 live ingestion | 🟢 |
| **G · Synthetic** | scaling curve; alignment sweep | 🟢 |

A and B are the expensive ones and must be done once, together. C is where the result actually
changes. D onward is where the PoC becomes presentable.

---

## 10 · What this project does not claim

Carried forward from v1, plus new ones earned by the wider scope.

1. **Not a production system.** No online A/B, no real traffic, no serving SLA.
2. **Interaction ≠ enjoyment.** An Amazon review is a purchase-adjacent signal; a Steam purchase
   is not a completed playthrough. Neither dataset observes whether anyone had fun.
3. **No claim of state-of-the-art.** The comparison set is one baseline and one floor,
   deliberately. Beating a well-tuned recent generative retriever is out of scope.
4. **Explanations are faithful to the evidence payload, not to the model's internal
   computation.** They are post-hoc rationalisations over auditable inputs — useful and
   testable, but not mechanistic interpretability. Say this out loud in the writeup.
5. **The synthetic study characterises the method, not the world.**

---

## 11 · Results table to be filled

The shape of the answer, so the experiments have somewhere to land.

**Ranking, full catalog**

| dataset | model | R@10 | NDCG@10 | MRR@10 | coverage | Gini |
|---|---|---|---|---|---|---|
| Amazon | popularity | | | | | |
| Amazon | item-ID SASRec (d=256, L=4) | | | | | |
| Amazon | **SID-LLM (beam=20)** | | | | | |
| Steam | popularity | | | | | |
| Steam | item-ID SASRec (d=256, L=4) | | | | | |
| Steam | **SID-LLM (beam=20)** | | | | | |

**Cold start**

| split | model | R@10 | NDCG@10 |
|---|---|---|---|
| day-zero items (C3) | baseline / SID-LLM | | |
| new users, genres only (C4) | baseline / SID-LLM | | |

**Intent (C5)** — NDCG@10 and attribute precision@10, SID-LLM vs encoder-only `describe()`.

**Explanations (C6)** — faithfulness rate, counterfactual sensitivity, human mean rating.

**Ablations** — semantic vs random hierarchical ID · levels 2/3/4 · codebook 128/256/512 ·
trie on/off · sliding windows on/off · capacity 2×2.

**Latency (C2)** — ms/query vs catalog size, both models, three catalog sizes.