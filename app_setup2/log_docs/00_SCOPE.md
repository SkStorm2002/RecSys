# 00 · Scope

*What we are building, in plain words, in the order we build it.*

**Status:** stage 1 is measured; everything from stage 2 on is still a target. Numbers marked
"measured" came out of a real run — see `RUNLOG.md`.
**Last updated:** 2026-08-12

---

## 1 · The thing, in one paragraph

We are building a game recommender that works differently from the normal kind. The normal kind
gives every game a secret ID number and a list of learned coordinates, then scores all 14,624 games
in the catalog and sorts them. Ours gives every game a short **address** — four numbers derived from
what the game *is* (its title, genre, tags, description) — and then trains a small language model to
**say the address of the game you should play next**. It emits four tokens. That's the whole
recommendation.

We do this on the **Steam** dataset, and we compare it against two honest opponents: a properly
tuned SASRec (the standard strong approach) and a popularity floor (what you get for doing nothing
clever). We measure everything against the full catalog, report confidence intervals, and write
down in advance what result would prove us wrong.

---

## 2 · Why bother — what the address buys us

Three things, and only the third is what the project is really about.

1. **Cost stops growing with the catalog.** Saying four tokens costs the same whether there are
   14,624 games or 10 million. The normal approach has to touch every game, every request.
2. **A game released yesterday is immediately recommendable.** It has a description, so it gets an
   address, so it lands next to genuinely similar games. The normal approach cannot do this at all —
   a game that was never trained on has random coordinates, so it is a random point in space.
3. **There is a reason you can point at.** When we recommend a game whose address starts `(12, 45)`
   and you already own a game whose address starts `(12, 45)`, that shared prefix is *the actual
   structure the model used* — not a story invented afterwards. Two arbitrary coordinate lists have
   no shared anything you can name.

Point 3 is the project. Points 1 and 2 are the machinery that makes point 3 possible, and the rest
of this document is about measuring all three honestly.

---

## 3 · What we are NOT building

Stated up front so scope creep is visible when it happens.

- **Not a production system.** No online A/B test, no real traffic, no uptime target.
- **Not a claim of state-of-the-art.** We compare against one baseline and one floor, deliberately.
- **Not two datasets.** Steam only. Amazon is out of scope — see `DECISIONS.md` for why.
- **Not a chat product.** Free-text intent is Tier 2, deferred, and may never be built.
- **Not measuring enjoyment.** A Steam purchase is not a finished playthrough. We observe that
  someone acquired a game, nothing more.
- **Not a play history — a review history.** The corpus records reviews, and a user reviews only
  a fraction of what they own. "User X's sequence" means the games they wrote reviews for, in
  the order they wrote them, used as a proxy for acquisition order. Standard for this corpus,
  but it is a proxy and we say so.
- **Not mechanistic interpretability.** Our explanations are faithful *to an evidence payload*, not
  to the model's internal computation. They are auditable rationalisations, which is useful and
  testable, but it is a weaker claim and we say so out loud.

---

## 4 · The pipeline, stage by stage

Each stage reads the previous stage's files and writes its own. Nothing is passed in memory — a
stage that runs on Kaggle and a stage that runs on the laptop can only share files. That constraint
is what defines the whole architecture, and it is described in `01_ARCHITECTURE.md`.

### Stage 1 — Data preparation

| | |
|---|---|
| **in** | The Kaggle *Game Recommendations on Steam* dump: 41.2 M reviews, 13.8 M users, 50,872 games |
| **out** | `items.parquet` · `sequences.parquet` · `splits.json` · `stats.json` |
| **runs on** | M2 Mac |

*Full detail — what each raw file holds, how it becomes each artifact, and which code file
does it — is in [`03_DATA.md`](03_DATA.md).*

**What happens.** We turn a pile of reviews into per-user sequences of games in the order they were
acquired, then throw away everything too sparse to learn from.

- **5-core filter** — drop any user with fewer than 5 games and any game with fewer than 5 users,
  repeatedly until stable. A game seen 3 times teaches the model nothing and pollutes the catalog.
- **Consecutive-repeat dedupe** — `A A A B` becomes `A B`. Repeats are usually logging artifacts,
  and predicting "the same game again" is a fake win.
- **Chronological sort**, then the **leave-one-out split**: everything but the last two games is
  training, the second-to-last is validation, the last is the test target.
- **Also a temporal split** — pick a date T, everything before is training, everything after is
  test. Slower to reason about but it does not leak (see §6).
- **Day-zero holdout carved out here** — a set of games with *zero* training interactions, removed
  **before anything is embedded**, so nothing downstream can accidentally see them.

- **User subsample** — full 5-core over the corpus leaves ~1.9 M sequences, roughly 12× what a
  12-hour Kaggle session can absorb. We draw a seeded 160,000 from the 1,910,831 users with at
  least 5 reviews, then run the 5-core to a genuine fixpoint on that.

**Measured result: 14,624 games, 158,685 user sequences, 1,845,111 interactions, mean sequence
length 11.6.**

### Stage 2 — Eval harness

| | |
|---|---|
| **in** | `splits.json` + `sequences.parquet`, and any model's ranked predictions |
| **out** | `per_user.parquet` · `results.json` · `report.md` |
| **runs on** | M2 Mac |

*Built and validated. Detail in [`learning/evaluation/NOTES.md`](learning/evaluation/NOTES.md).*

**This is built before any model exists.** That ordering is deliberate: an evaluation written after
the models is grading your own homework, and the previous attempt at this project reported numbers
that could not support the conclusions drawn from them.

What it computes:

- **Recall@K** — did the right answer appear in the top K at all?
- **NDCG@K** — did it, and how near the top? This is the headline metric. Rank 1 scores 1.000,
  rank 10 scores 0.289.
- **MRR@K** — average of 1/rank. Harsher, conventional, cheap.
- **Coverage** — what fraction of the 14,624 games ever get recommended to anyone? A model that
  only ever surfaces 200 games has 14,424 dead items.
- **Gini** — how unequally recommendations are spread. High Gini means the model just relearned
  that popular things are popular.
- **Bootstrap confidence intervals** and a **paired Wilcoxon test** between models. No claimed win
  without p < 0.05.

**The hard rule: full catalog, always.** The common shortcut is to rank the right answer against 100
random games instead of all 14,624. That shortcut is provably broken — Krichene & Rendle (KDD 2020)
showed sampled metrics do not preserve "model A beats model B", *not even in expectation*. At 14,624
items, full scoring is one matrix multiplication. There is no cost argument, so there is no excuse.
`scripts/evaluate.py` refuses to run if `eval.full_catalog` is false — a tripwire, not a knob.

**How we know a harness with nothing to measure is correct.** Two instruments, whose scores are
arithmetic rather than empirical: an **oracle** that places every target the top-K can hold must
read NDCG@10 exactly 1.000, and a **random** ranker must land at k/N ≈ 0.00068. Both do — see
`RUNLOG.md`. Neither is a baseline; the popularity floor is the first real lane, in stage 3.

The measured oracle Recall@10 on the temporal split is **0.993, not 1.000**, and that is correct:
a user with more than 10 correct answers cannot fit them in a top-10. Which is also why **NDCG is
the headline metric** — it normalises by the best achievable ranking, and Recall cannot.

### Stage 3 — Baselines

| | |
|---|---|
| **in** | `sequences.parquet`, `splits.json` |
| **out** | `sasrec.pt` · `metrics.json` |
| **runs on** | M2 (popularity) · Kaggle (SASRec) |

Two opponents, both taken seriously.

- **Popularity floor** — count interactions per game, sort, return the top 10, same for everyone
  (minus games already owned). If a sophisticated model cannot beat this, the sophistication bought
  nothing. This is not a formality: Ferrari Dacrema et al. (RecSys 2019) reproduced 12 neural
  recommenders and found **11 could be beaten by simple methods**.
- **item-ID SASRec** — a transformer that reads a sequence of game IDs and predicts the next.
  Genuinely strong and widely used. Beating it is a real result. `d=256, L=4`.

**After this stage we have our first real number.** That matters — the previous attempt never got
here.

### Stage 4 — Embeddings

| | |
|---|---|
| **in** | `items.parquet` |
| **out** | `item_emb.npy` (N × 384) |
| **runs on** | M2 Mac |

Turn each game's text into 384 numbers using a frozen sentence encoder (`bge-small-en-v1.5`).

The one decision that matters here is **what text goes in**. The previous attempt fed in whole
product descriptions averaging 1,180 characters, 67.7% of which got truncated away, and much of what
survived was shipping boilerplate. We use a **short canonical string** instead:
`title + genres + tags + first 300 characters of the description`. Shorter, denser, and every part
of it is about the game.

### Stage 5 — Semantic IDs (RQ-VAE)

| | |
|---|---|
| **in** | `item_emb.npy` |
| **out** | `rqvae.pt` · `sids.parquet` (item_id, c0, c1, c2, c3) · `codebook_stats.json` |
| **runs on** | Kaggle |

This is where a game gets its address.

**What RQ-VAE does, plainly.** It has three codebooks, each a list of 256 candidate vectors. Given a
game's 384 numbers, it finds the nearest vector in codebook 1 and records its index — that's `c0`.
It subtracts that vector, leaving a *residual*: what codebook 1 failed to capture. It finds the
nearest vector in codebook 2 to the residual — that's `c1`. Subtract, repeat for `c2`. A fourth code
`c3` is just a counter breaking ties between games that landed on identical first three codes.

The result is hierarchical by construction: `c0` is a coarse category, `c1` refines it, `c2` refines
further. **That's why similar games share leading numbers**, and why the shared prefix is a real
reason rather than a coincidence.

Things that go wrong and are logged so we notice: **codebook collapse** (only a handful of the 256
codes ever get used), tracked via per-level perplexity, active-code count and Gini. Mitigated with
k-means initialisation and dead-code revival (unused codes get reset to real data points).

### Stage 6 — SID-LLM

| | |
|---|---|
| **in** | `sequences.parquet` + `sids.parquet` |
| **out** | LoRA `adapter/` · `sid_vocab.json` · `trie.pkl` |
| **runs on** | Kaggle |

The primary recommender. A small language model (Qwen3-0.6B) with the 1,024 semantic-ID codes added
to its vocabulary as new tokens, fine-tuned with LoRA to continue a sequence of addresses.

```
input:   user played (12,45,200,1) then (12,45,187,0) then (33,2,91,0)
output:  (12, 45, 203, 2)
```

**The training-data decision is the most important one in the project.** The previous attempt
trained on the last item of each sequence only, capped at 50,000 examples, for 1 epoch — meaning the
model saw each game about **0.72 times**. You cannot learn a catalog from less than one look at each
item. We use **sliding windows over every position, no cap, at least 3 epochs**, which is roughly
**50× more supervision from the identical data**.

**Getting a ranked top-10 out of it.** Sampling four tokens gives you a guess, not a ranking. We use
**trie-constrained beam search**: build a prefix tree of every valid address, and at each decoding
step mask out any token that would lead somewhere no game lives. Every beam is guaranteed to land on
a real game. Beam width 20 gives a genuine ranked list.

### Stage 7 — Retrieval and fusion

| | |
|---|---|
| **in** | `item_emb.npy`, `sequences.parquet` |
| **out** | FAISS index, co-visitation counts, a fused ranker |
| **runs on** | laptop |

Dense similarity search (FAISS, exact — at 14,624 items brute force is sub-millisecond) plus
co-visitation counts, fused with the generative lane.

**This is not optional and it is not padding.** The LIGER paper measured TIGER-style generative
retrieval scoring **0.0 cold-start Recall@10** on three datasets including Steam. Not because the
addresses were bad — because an unseen game's probability never gets high enough to enter the beam
search at all. Fusion is the documented fix, and our day-zero claim depends on it.

### Stage 8 — Explanations

| | |
|---|---|
| **in** | A recommendation + the user's library + the SID map |
| **out** | An explanation plus the evidence it was built from |
| **runs on** | laptop |

The point of the whole thing. The explainer receives a structured **evidence payload** and may use
nothing else:

```
user_library:      [(title, genres, tags), ...]
candidate:         title, genres, tags, description_snippet
sid_relationship:  shared prefix depth with library items, what that prefix cluster contains
lane_signal:       rank, score, which lane surfaced it
```

Any statement in the explanation not supported by a field in that payload is a **failure**, not a
style problem. And it must name *which* library game drove the recommendation — "because you like
action games" is a template; "shares a semantic family with Hollow Knight and Ori, both in your
library" is grounded.

Measured two ways: **faithfulness** (decompose the explanation into atomic claims, check each
against the payload) and **counterfactual sensitivity** (swap in a different candidate's evidence —
if the text barely changes, it was a template all along). The second is the sharp one.

### Stage 9 — The live day-zero demo

| | |
|---|---|
| **in** | A game title typed by a human |
| **out** | That game, recommendable, in seconds |
| **runs on** | laptop |

Name a game released in 2026. Nothing after 2018 exists in the Steam corpus. The system fetches its
description, embeds it with the same frozen encoder, runs it through the **frozen** RQ-VAE, gets an
address, and inserts it into the trie. It is now recommendable. No retraining, no new parameters.

An item-ID model cannot do this at all — there is no coordinate row for it and no interactions to
learn one from. This turns the strongest claim from a table row into thirty seconds of live demo.

---

## 5 · What we claim, and what would prove us wrong

A claim without a stated kill condition is marketing. Full detail in `02_CLAIMS.md`.

**Tier 0 — the validity gate.** Run first, because it can invalidate everything below it.

> **Do the addresses mean anything?** Rebuild with the same 4-token structure and the same vocabulary
> size, but assign the codes **at random**. If random ties with semantic, then the benefit was never
> about meaning — it was about tokenization (14,624 rare IDs replaced by ~1,024 frequently-seen
> shared tokens, which is easier to learn regardless of what they signify). And if that is the story,
> the day-zero claim collapses, because you cannot compute a *random* code from a new game's
> description.

**Tier 1 — the four that carry the thesis.**

| claim | measured by | dies if |
|---|---|---|
| What generation **costs** in accuracy | NDCG@10, full catalog, vs SASRec and popularity | — (we report the gap either way) |
| Day-zero games are recommendable | Recall@10 on zero-interaction items | it lands at the random floor |
| Explanations are grounded | faithfulness rate + counterfactual sensitivity | sensitivity is low — it's a template |
| Cost is flat in catalog size | ms/query at 3 catalog sizes | the curve slopes with N |

**On the accuracy claim specifically:** we are *not* claiming we will win. LIGER measured plain dense
retrieval beating TIGER on Steam (Recall@10 0.201 vs 0.190) at exactly our scale. The honest,
defensible result is a measured cost reported alongside three things the baseline structurally
cannot do. We would rather publish "−8% NDCG@10, and here is the live day-zero demo" than claim a
win the literature says we will not get.

**Tier 2 — named, dated, not scheduled.** New-user cold start · free-text intent · the supervision
scaling curve. Real work, out of the current build.

---

## 6 · Two things that are easy to get wrong

**Sampled negatives.** Covered in stage 2. The short version: ranking against 100 random games
instead of the full catalog produces numbers that cannot support comparisons between models. Banned
everywhere in this project.

**Leakage in the split.** Leave-one-out trains on everything except each user's last two games. But
user A's *test* game might be from 2015 while user B's *training* games are from 2017 — so the model
learns from the future to predict the past. Real deployments never have tomorrow's data. We report
**both** splits: leave-one-out for comparability with published SASRec and TIGER numbers, and the
temporal split for honesty and for anything cold-start. Where they disagree, that disagreement is
itself a finding.

---

## 7 · Three machines, and how work moves between them

| machine | specs | does |
|---|---|---|
| **M2 Mac** | 8 GB, MPS, no CUDA | planning, data prep, embeddings, evaluation, docs |
| **Kaggle** | T4/P100, 12-hour sessions | all training: SASRec, RQ-VAE, SID-LLM |
| **NVIDIA laptop** | 36 GB RAM, 6 GB VRAM | inference, the UI, the demos, testing |

Because sessions get switched mid-project, two things carry the state:

1. **Artifacts live on a private Hugging Face Hub repo.** Each stage pulls what it needs and pushes
   what it made. Nothing large ever enters git.
2. **`RUNLOG.md` is append-only** and records, per run: the date, which machine, which stage, the
   config hash, the git SHA, what came out and what it scored. Every artifact also carries a
   `manifest.json` recording the **hashes of the inputs it consumed** — so a stale artifact is
   detectable rather than silently used.

Kaggle's T4 and P100 are pre-Ampere, so training is **fp16, not bf16**.

---

## 8 · Build order and what "done" means

| phase | what | where |
|---|---|---|
| 0 | Scaffold + these docs | M2 |
| 1 | Data prep + **eval harness** | M2 |
| 2 | **Walking skeleton** — popularity + SASRec + the first real NDCG@10 | M2 + Kaggle |
| 3 | Embeddings + RQ-VAE + semantic IDs | M2 + Kaggle |
| 4 | **UI v1** on real data | laptop |
| 5 | SID-LLM: SFT data, training, trie, beam search | Kaggle |
| 6 | **Tier 0 gate** — semantic vs random IDs | Kaggle |
| 7 | Tier 1 claims — accuracy cost, day-zero, latency | Kaggle + laptop |
| 8 | Explanations | laptop |
| 9 | Live day-zero demo + polish | laptop |

**A phase is done when all four hold:**

1. It runs end-to-end and produces its artifacts.
2. `ruff` is clean and the smoke tests pass.
3. `RUNLOG.md` has an entry saying what ran, where, and what it scored.
4. `learning/<component>/` has `NOTES.md` (how it works and why it is built that way) and `QUIZ.md`
   (the questions an interviewer would ask about it).

**Phase 6 is a gate, not a step.** If random IDs tie semantic ones, phases 7–9 get re-scoped before
they are built, and the project's story changes to "this is about tokenization, not meaning" — which
would be a genuine and publishable finding, just a different one.

---

## 9 · Where the rest lives

- `01_ARCHITECTURE.md` — the code structure, the artifact schema, and why the interface between
  components is a file rather than a Python class
- `02_CLAIMS.md` — every claim with its metric and kill condition
- `03_DATA.md` — what the raw corpus is, how it becomes the four artifacts, and which code
  file does each part
- `04_SYNC.md` — the runbook for moving artifacts between the three machines
- `DECISIONS.md` — dated record of choices and the reasoning, so they don't get relitigated
- `RUNLOG.md` — what was actually run, where, and what it produced
- `learning/` — the conceptual material, written to be read cold
