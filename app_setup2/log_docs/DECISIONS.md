# Decisions

*Dated record of choices and the reasoning behind them, so they don't get relitigated. Newest first.*

Each entry names the **trigger that would reverse it** — a decision you cannot imagine changing your
mind about is a belief, not a decision.

---

## 2026-08-11 · The corpus is the Kaggle dump, not the Kang & McAuley crawl

**Decision.** Stage 01 reads the Kaggle *Game Recommendations on Steam* dump — 41.2 M reviews,
13.8 M users, 50,872 games across four files — rather than the Kang & McAuley 2018 crawl the
original config named.

**Why.** It is the corpus that is actually available, it is larger and more recent (through
2022-12 rather than 2018), and it ships description text and community tags in the same
download, which the semantic-ID stage needs. The Kang & McAuley figures the docs quoted
(11,667 items / 158,091 sequences) were never reachable from it.

**What it cost.** Two doc claims turned out to be false and are corrected above: this corpus has
**441 free-text community tags, not 22 curated genres**, and its measured mean sequence length is
**11.6, not ~13**. `embed.text_template` lost its `{genres}` slot. Catalog size is now **14,624**.

**Reversal trigger.** A reviewer requiring comparability with a specific published Steam number
that only the Kang & McAuley split supports. The pipeline is corpus-shaped only inside
`data_prep/steam.py`; `protocol.py` would not change.

---

## 2026-08-11 · A seeded 160,000-user subsample, not the full 5-core

**Decision.** Draw 160,000 users from the 1,910,831 with at least 5 reviews, seed 42, *then*
run the 5-core to a fixpoint. Yields 158,685 sequences / 14,624 items / 1,845,111 interactions.

**Why.** Full 5-core over the corpus leaves ~1.9 M sequences. With sliding-window SFT over every
position that is roughly 12× what a 12-hour Kaggle session can absorb, and the supervision
density — not the corpus size — is the thing this project is trying to get right. 160k lands at
the scale published Steam benchmarks sit at, so the numbers stay legible to a reader.

The draw is `permutation(...)[:n]`, not `choice(size=n)`, so samples are **nested**: growing `n`
adds users rather than reshuffling them. Otherwise re-tuning the size would silently swap which
users were in the data, and every metric shift would be attributed to the wrong cause.

**Reversal trigger.** SASRec underfitting at this scale, or item coverage proving too thin for
the tail analysis. It is one config key (`protocol.user_subsample`) and a re-run.

---

## 2026-08-11 · `sequences.parquet` is long, not one row per user

**Decision.** One row per interaction with `position` / `rev_position` / `n_user` columns,
rather than one row per user holding a list of item ids. `protocol.user_histories()` is the
named way back to the list form.

**Why.** The consumers want filters and joins, not lists: co-visitation needs item pairs per
user (a self-join), the popularity floor is a `value_counts()`, and evaluation needs
`(user, target)` pairs. A list column in pandas would be 158k object-dtype cells each wrapping a
small array — slower to load, several times the memory, and it loses the columnar compression
that keeps the file at 12 MB. It also lets `max_seq_len` be a **non-destructive** predicate
(`rev_position < 50`) instead of a truncation that would invalidate the 5-core just computed.

**Reversal trigger.** A profile showing whole-sequence access dominating, which would mean the
groupby is being paid repeatedly in a hot loop rather than once at load.

---

## 2026-08-11 · Restart, component-first

**Decision.** Abandon the contracts-and-UI-first structure. Rebuild from scratch, one component
folder per pipeline stage, with artifacts on disk as the interface between them. The old tree is
frozen on the `setup_1` branch and is never imported, depended on, or benchmarked against.

**Why.** The previous tree reached 3,919 lines with **zero lines of actual recommender**: 646 lines
of synthetic stub, ~1,400 of Streamlit UI, ~700 of contracts, ~700 of tests. Four specific causes:

1. A 14-method `RecommenderService` Protocol was frozen before any model existed, so every component
   had to satisfy an interface designed against imagination rather than against a working pipeline.
2. UI-first made the stub the de-facto specification — it had to fake semantic IDs, lanes and
   evidence payloads, all of it scheduled for deletion at component 11.
3. The spec was a research proposal, not a build plan: 7 flat claims, 2 datasets, 3 sweeps, no
   walking skeleton. Nothing was ever end-to-end.
4. Ceremony scaled with the abstraction rather than with working code — a conformance suite and
   strict typing guarding a seam that had exactly one implementation, and that one was fake.

**Reversal trigger.** If two genuinely different `Recommender` implementations need to coexist (say,
a local one and a served API one), extract a Protocol *then*, from working code.

---

## 2026-08-11 · Steam only; Amazon dropped

**Decision.** Steam is the only dataset. Amazon Reviews 2023 Video Games is out of scope entirely.
The `data_prep/` interface stays dataset-agnostic so it *could* be added, but it is not promised
anywhere.

**Why Steam is better here, not merely cheaper:**

- **Mean sequence length ~13 vs Amazon's ~5.** This is the big one. The previous build's
  `0.72 examples per item` failure lives in short sequences. *(Measured on the corpus we
  actually used: **11.6**. Still more than twice Amazon's, so the reasoning holds.)*
- **Real content labels**, rather than Amazon's inferred-genre sidecar. *(Corrected
  2026-08-11: this originally said "22 native genres". The corpus we used has **441 free-text
  community tags**, not a curated genre taxonomy — see the corpus-swap entry below. Tags are
  richer but noisier; we use the corpus-wide top 25 as a genre proxy.)*
- **No non-game contamination.** Amazon Video Games is ~43% mice, headsets and cables pre-filter — a
  problem that invalidated the previous build's entire cascade.
- **14,624 items vs 26,334** — every stage roughly halves, which matters inside Kaggle's 12-hour
  sessions.
- **LIGER published Steam numbers** (dense 0.201 vs TIGER 0.190 Recall@10), giving us an external
  reference to sanity-check against. Amazon Video Games has no comparable published row.
- It is the literal product story: "added to library, therefore played" is what Steam records and
  what Amazon only proxies via review-writing.

**Why not merge the two corpora** (asked and rejected): no user appears in both, so a merged
interaction matrix is block-diagonal and yields **zero** cross-dataset collaborative signal.
Meanwhile the same game sold on both platforms would receive **two different semantic IDs**, directly
contradicting the "similar games share a prefix" property we are trying to demonstrate. Avoiding that
needs title-level entity resolution — a messy sub-project with no payoff here. The two interaction
semantics also differ (wrote-a-review vs purchased-and-played), so merged metrics would describe
neither.

**Reversal trigger.** A reviewer or interviewer pushing hard on single-dataset generalisation. The
mitigation is cheap: run Amazon once through the identical pipeline as one extra results row, no
sweeps, no separate tuning.

---

## 2026-08-11 · Claims re-tiered from 7 flat to 0/1/2

**Decision.** Tier 0 = the semantic-vs-random validity gate. Tier 1 = accuracy cost, day-zero items,
faithful explanations, constant-time. Tier 2 = new-user cold start, free-text intent, scaling curve.

**Why.** The original 7 were **flat** — free-text intent sat at the same rank as explanations, and
the one experiment capable of invalidating the whole thesis was filed as a footnote under
"ablations". Promoting it to a gate means we learn early whether the project's premise holds.

The second change is the reframe of the accuracy claim from *"generative retrieval is competitive
with item-ID ranking"* to *"what does generation cost"*. LIGER measured dense beating TIGER on Steam
at our exact scale. Claiming a win we expect to lose is how a portfolio project becomes
non-credible; measuring the cost and setting it beside three capabilities the baseline structurally
lacks is the stronger and more defensible story.

**Reversal trigger.** Tier 0 landing decisively in favour of semantic IDs *and* Tier 1 accuracy
coming out flat-or-better — at which point the accuracy claim can be stated more strongly, because
it would then be earned.

---

## 2026-08-11 · Artifacts on Hugging Face Hub

**Decision.** A private HF Hub repo is the artifact store. `core/hub.py` provides
`push_artifact` / `pull_artifact`. Nothing large ever enters git.

**Why.** Work moves between three machines — Kaggle for training, an NVIDIA laptop for inference and
demos, an M2 Mac for prep and evaluation — and Kaggle wipes `/kaggle/working` at session end. HF Hub
works identically from all three, versions its contents, and needs one token. Kaggle Datasets was the
alternative but is clumsy off Kaggle; manual file-copying was rejected as friction paid on every
single session switch.

**Reversal trigger.** Artifacts exceeding HF's comfortable free-tier size, or needing to be public
before the project is ready to be public.

---

## 2026-08-11 · Plain YAML configs, not Hydra

**Decision.** One YAML per stage, loaded into a frozen dataclass and hashed by `core/config.py`
(~60 lines). No Hydra, despite the earlier build notes recommending it.

**Why.** Hydra's two real payoffs are multirun sweeps and composed config groups. The only sweep in
scope is the RQ-VAE grid, which is a 15-line loop. Its per-run timestamped output directory also
fights our artifact layout, which is keyed by **stage** precisely so stages can be re-run
independently and cached by input hash.

**Reversal trigger.** More than two genuine hyperparameter sweeps. At that point Hydra earns its
place and the migration is mechanical.

---

## 2026-08-11 · UI after the walking skeleton, never against a stub

**Decision.** The Streamlit UI is built at phase 4, once popularity and SASRec produce genuine
recommendations from real Steam data.

**Why.** Not at the start — that is what stalled the previous attempt, and it produced 646 lines of
stub whose only job was to be convincing enough to build a UI against. Not at the very end either:
this is a portfolio project, so a demo surface that exists for most of the build is worth real
scheduling priority. Phase 4 is the first moment a UI can render something true.

**Reversal trigger.** None expected. If phase 2's numbers are broken, the UI slips until they aren't.

---

## 2026-08-11 · Qwen3-0.6B + LoRA for the SID-LLM

**Decision.** Qwen3-0.6B, LoRA, fp16, with 1,024 semantic-ID tokens added to the vocabulary.

**Why.** It fits everywhere it needs to: a Kaggle T4 trains it, and 1.2 GB of fp16 weights serve
comfortably inside the laptop's 6 GB VRAM. A pretrained LLM (rather than a from-scratch decoder) also
keeps the explanation lane and any future intent work on the same model.

Kaggle's T4/P100 are pre-Ampere, so **fp16, not bf16**.

**Reversal trigger.** SFT not fitting inside a 12-hour Kaggle session. Fallback is a from-scratch
TIGER-style encoder–decoder at ~13 M parameters — which is what TIGER itself used, so it is a
downgrade in convenience rather than in fidelity to the method.

---

## 2026-08-11 · Eval harness before any model

**Decision.** Phase 1 builds full-catalog metrics, bootstrap CIs and paired significance tests before
phase 2 trains anything.

**Why.** Carried forward deliberately from the previous plan, which got this one call right. An
evaluation written after the models is grading your own homework, and the v1 build reported
sampled-negative Hit@10 numbers that could not support the conclusions drawn from them.

**Reversal trigger.** None. This one is load-bearing.
