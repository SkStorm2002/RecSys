# 4 · How we measure

*Half of this project's credibility is in the evaluation, not the model. This document
explains every number that will appear in a results table.*

---

## The setup

For each user we know their real sequence. We hide the last game, ask the model to predict
it, and check whether it did.

```
Hollow Knight → Celeste → Ori → [Blasphemous]
└──────── shown to the model ────────┘   └─ hidden: the answer
```

The model returns a ranked top-10. Every metric below is a different way of scoring "was
the answer in there, and how high up".

---

## The accuracy metrics

### Recall@10 — did we get it?

> Of all test users, what fraction had the correct answer somewhere in their top 10?

Recall@10 = 0.06 means we got it right 6% of the time. That sounds terrible. It isn't —
it's normal for this task. There are 26,000 possible answers and random guessing gives you
0.0004. Published state-of-the-art on comparable Amazon datasets is around 0.065.

Simple, but blind to *where* in the list the answer was. Rank 1 and rank 10 score the same.

### NDCG@10 — did we get it, and how high?

**N**ormalized **D**iscounted **C**umulative **G**ain. It's Recall with a position discount:
being right at rank 1 is worth more than at rank 10.

The discount is `1 / log₂(rank + 1)`:

| rank of the correct answer | credit |
|---|---|
| 1 | 1.000 |
| 2 | 0.631 |
| 5 | 0.387 |
| 10 | 0.289 |

"Normalized" means it's divided by the best achievable score, so it lands between 0 and 1.

This is **the headline metric** — the one the project's claim C1 is stated in ("confirmed
if SID-LLM ≥ baseline on NDCG@10 on both datasets"). It's the headline because in a real
product, position matters enormously; nobody scrolls.

### MRR@10 — Mean Reciprocal Rank

The average of `1/rank`. Rank 1 → 1.0, rank 2 → 0.5, rank 4 → 0.25, not in top 10 → 0.

A harsher discount than NDCG. Reported alongside because it's conventional and cheap.

---

## The trap: sampled negatives

This is the most important idea on the page, and the thing v1 got wrong.

Ranking the true answer against all 26,000 games is work. So a very common shortcut is:
pick **100 random games** the user didn't interact with, and check whether the model ranks
the true answer above those 100. Much cheaper.

**This shortcut is broken**, and provably so. Krichene & Rendle (KDD 2020) showed sampled
metrics are *inconsistent* with the real thing — they do **not preserve relative
statements**. "Model A beats model B on sampled Hit@10" tells you nothing reliable about A
vs B on the true metric. Not approximately, **not even in expectation**. At small sample
sizes every metric degenerates toward the same thing (AUC).

The intuition: 100 random games out of 26,000 are almost all wildly irrelevant. Beating
them is easy for any model. The comparison happens in the easy region, where models don't
differ, and you learn nothing about the hard region, where they do.

**v1 reported Hit@10 against 100 sampled negatives on 2,000 users.** Those numbers cannot
support the conclusions drawn from them.

**v2 rule: full catalog, always.** At 26,000 items that's one matrix multiplication — a few
seconds. There is no cost argument, so there is no excuse. It's written into `CLAUDE.md` as
non-negotiable.

---

## Beyond accuracy

A model can score well and still be useless as a product.

**Coverage** — what fraction of the catalog ever appears in *anyone's* top 10? If a model
only ever recommends 200 of 26,000 games, the other 25,800 are dead stock.

**Gini coefficient** — how unequally recommendations are spread. 0 = perfectly even, 1 =
everything goes to one item. Borrowed from economics, where it measures income inequality.
High Gini means popularity bias: the model has learned to recommend blockbusters.

**Mean popularity rank** — are recommendations drawn from the head or the long tail? A
model that just relearned "popular things are popular" scores well on accuracy while adding
nothing over the floor lane.

These matter here specifically because the pitch is cold start and discovery. A model that
only surfaces hits is not doing the job, whatever its NDCG says.

---

## Confidence intervals: is the difference real?

If SID-LLM scores NDCG@10 = 0.041 and SASRec scores 0.038, is that a win or noise?

**Bootstrap confidence intervals** answer it. Take your per-user scores, resample them with
replacement a few thousand times, recompute the average each time, and look at the spread.
If the 95% interval for the difference excludes zero, the gap is real.

Plus a **paired significance test** (Wilcoxon signed-rank) across per-user scores — "paired"
because both models are scored on the *same* users, which removes user-difficulty as a
confound and makes the test much more sensitive.

The bar: **no claimed win without p < 0.05.** v1 reported some numbers with no intervals at
all.

---

## Cold start, and the leakage problem

Two separate things, measured separately.

**New item (day-zero), claim C3.** Hold out a set of games with **zero** interactions in
training. After training finishes, inject them: description → embedding → frozen RQ-VAE →
address. No retraining. Measure Recall@10 on held-out interactions involving them.

The baseline scores at the random floor here *by construction* — a never-seen game has a
randomly initialised vector. That's the point: this is a claim item-ID models structurally
cannot contest.

**New user, claim C4.** Users with genre picks and no history. Measure NDCG@10 against
their actual first interaction, plus genre-precision@10 (what fraction of recommendations
match a chosen genre).

### Why the split method matters

The conventional split is **leave-one-out**: for each user, train on all but their last two
interactions, validate on the second-to-last, test on the last.

It has a leak. User A's *test* interaction might be from 2019, while user B's *training*
interactions are from 2021. The model gets to learn from the future when predicting A's
past. In the real world you never have tomorrow's data.

The alternative is a **temporal global split**: pick a date T; everything before is
training, everything after is test. No time travel possible. Day-zero items are then
naturally defined as games whose first interaction is after T.

We report **both**: leave-one-out for comparability with published SASRec/TIGER numbers,
and temporal for honesty and for cold start. Where they disagree, that disagreement is
itself a finding.

---

## What each project claim needs

| claim | metric | dies if |
|---|---|---|
| **C1** competitive accuracy | NDCG@10, full catalog, both datasets | SID-LLM trails the baseline after the supervision fix |
| **C2** constant-time | ms/query at 3 catalog sizes | the curve slopes with catalog size |
| **C3** day-zero items | Recall@10 on zero-interaction items | ≈ the random floor |
| **C4** new users | NDCG@10 + genre-precision@10 | — |
| **C5** reads free text | intent NDCG@10 + attribute precision@10 | the encoder-only arm matches it |
| **C6** faithful explanations | faithfulness rate + counterfactual sensitivity | sensitivity is low (it's a template) |
| **C7** supervision needed | accuracy vs examples-per-item curve | — |

Every claim has a **kill condition**. The problem statement's own line: *a claim without a
kill condition is marketing.*

---

## The number that explains v1's disappointing results

v1's chat lane scored `exact_all4_acc = 0.015` — it got the full four-token address right
1.5% of the time.

The cause wasn't the architecture. It was supervision volume. v1 trained on:

- only the **last** item of each sequence (not every position)
- capped at **50,000** examples (18.4% of what was available)
- for **1 epoch**

Net: the model saw each game about **0.72 times** during training. You cannot learn a
26,000-item catalog from less than one look at each item.

v2's fix: sliding windows over every position, no cap, ≥3 epochs → roughly **12+ examples
per item**, about **50× more supervision from the same data**. The problem statement calls
this the single highest-leverage item on the page, and says no architectural change should
be judged until it lands. That's why claim C7 exists at all — it turns v1's central weakness
into a measured property of the method rather than an embarrassment.

---

**Next:** [Glossary](05-glossary.md), or go to
[the C0 walkthrough](../C0-contracts/explained/01-the-architecture-problem.md).
