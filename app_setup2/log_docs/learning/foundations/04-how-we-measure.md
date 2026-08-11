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

Recall@10 = 0.20 means we got it right 20% of the time. On Steam that's roughly the right
ballpark: LIGER reports dense retrieval at 0.201 and TIGER at 0.190. Random guessing gives
you 10/14,624 ≈ **0.00068**, so 0.20 is about 290× the floor.

(Sparser datasets score far lower — around 0.065 on Amazon Beauty — which is why a
Recall@10 only ever means something *next to its own dataset's floor and its own dataset's
published numbers*. Comparing across datasets is meaningless.)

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

This is **the headline metric** — the one the accuracy claim is stated in. It's the headline
because in a real product, position matters enormously; nobody scrolls.

### MRR@10 — Mean Reciprocal Rank

The average of `1/rank`. Rank 1 → 1.0, rank 2 → 0.5, rank 4 → 0.25, not in top 10 → 0.

A harsher discount than NDCG. Reported alongside because it's conventional and cheap.

---

## The trap: sampled negatives

This is the most important idea on the page, and the thing the previous build got wrong.

Ranking the true answer against all 14,624 games is work. So a very common shortcut is:
pick **100 random games** the user didn't interact with, and check whether the model ranks
the true answer above those 100. Much cheaper.

**This shortcut is broken**, and provably so. Krichene & Rendle (KDD 2020) showed sampled
metrics are *inconsistent* with the real thing — they do **not preserve relative
statements**. "Model A beats model B on sampled Hit@10" tells you nothing reliable about A
vs B on the true metric. Not approximately, **not even in expectation**. At small sample
sizes every metric degenerates toward the same thing (AUC).

The intuition: 100 random games out of 14,624 are almost all wildly irrelevant. Beating
them is easy for any model. The comparison happens in the easy region, where models don't
differ, and you learn nothing about the hard region, where they do.

**The previous build reported Hit@10 against 100 sampled negatives on 2,000 users.** Those
numbers cannot support the conclusions that were drawn from them.

**The rule here: full catalog, always.** At 14,624 items that's one matrix multiplication —
about a second. There is no cost argument, so there is no excuse. It's written into
`CLAUDE.md` as non-negotiable.

---

## Beyond accuracy

A model can score well and still be useless as a product.

**Coverage** — what fraction of the catalog ever appears in *anyone's* top 10? If a model
only ever recommends 200 of 14,624 games, the other 14,424 are dead stock.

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

If SID-LLM scores NDCG@10 = 0.104 and SASRec scores 0.098, is that a win or noise?

**Bootstrap confidence intervals** answer it. Take your per-user scores, resample them with
replacement a few thousand times, recompute the average each time, and look at the spread.
If the 95% interval for the difference excludes zero, the gap is real.

Plus a **paired significance test** (Wilcoxon signed-rank) across per-user scores — "paired"
because both models are scored on the *same* users, which removes user-difficulty as a
confound and makes the test much more sensitive.

The bar: **no claimed win without p < 0.05.** The previous build reported some numbers with
no intervals at all.

---

## Cold start, and the leakage problem

Two separate things, measured separately.

**New item (day-zero).** Hold out a set of games with **zero** interactions in training.
After training finishes, inject them: description → embedding → frozen RQ-VAE → address. No
retraining. Measure Recall@10 on held-out interactions involving them.

The baseline scores at the random floor here *by construction* — a never-seen game has a
randomly initialised vector. That's the point: this is a claim item-ID models structurally
cannot contest. It's **Tier 1**, and it's the strongest thing the project can say.

One warning that shapes the design: LIGER measured raw generative retrieval at **0.0** here,
because an unseen game's probability never gets high enough to enter the beam search. Dense
fusion is the documented fix and is in scope. We report the raw number *and* the fused
number, because the gap between them is itself the finding.

**New user.** Users with genre picks and no history. Measure NDCG@10 against their actual
first interaction, plus genre-precision@10 (what fraction of recommendations match a chosen
genre). Steam's community tags make this workable — but it's **Tier 2**, deferred, because it
needs a training task we haven't built.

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

Full detail in [`02_CLAIMS.md`](../../02_CLAIMS.md). The shape of it:

| tier | claim | metric | dies if |
|---|---|---|---|
| **0** | the addresses mean something | NDCG@10, semantic vs **random** IDs | random ties or wins |
| **1** | what generation *costs* | NDCG@10, full catalog | — (reported either way) |
| **1** | day-zero items work | Recall@10 on zero-interaction items | ≈ the random floor |
| **1** | explanations are grounded | faithfulness + counterfactual sensitivity | sensitivity is low (it's a template) |
| **1** | cost is flat in catalog size | ms/query at 3 catalog sizes | the curve slopes with N |
| **2** | new users · free text · scaling curve | *deferred, not scheduled* | — |

**Tier 0 runs first**, because it's the one result that can invalidate everything below it.

Note what the accuracy claim does *not* say. It doesn't promise a win — the published
evidence at our scale says we'll probably lose slightly, and claiming otherwise would be
setting up to either fail publicly or fudge the number. It promises a **measurement**.

Every claim has a **kill condition**: *a claim without a kill condition is marketing.*

---

## The number that explains the previous build's disappointing results

Its chat lane scored `exact_all4_acc = 0.015` — it got the full four-token address right
1.5% of the time.

The cause wasn't the architecture. It was supervision volume. It trained on:

- only the **last** item of each sequence (not every position)
- capped at **50,000** examples (18.4% of what was available)
- for **1 epoch**

Net: the model saw each game about **0.72 times** during training. You cannot learn a
catalog from less than one look at each item.

The fix: sliding windows over every position, no cap, ≥3 epochs → roughly **50× more
supervision from identical data**. This is the single highest-leverage change in the whole
project, and no architectural conclusion should be drawn until it lands.

It's also why "how much supervision does this method actually need?" is a listed Tier 2
claim rather than a forgotten embarrassment — the failure is worth turning into a measured
property of the method.

---

**Next:** [Glossary](05-glossary.md), or the project docs:
[`00_SCOPE.md`](../../00_SCOPE.md) and [`02_CLAIMS.md`](../../02_CLAIMS.md).
