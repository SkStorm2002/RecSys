# 1 · The problem we're solving

*No jargon. Everything that sounds like a technical term is defined the first time it
appears.*

---

## What a recommender does

You have a **catalog** — a list of games. Around 14,624 of them, from Steam. You have
**users** — around 158,000 of them — and for each user a **sequence**: the games they
acquired, in the order they did it.

```
user 4471:  Hollow Knight → Celeste → Ori and the Blind Forest → ???
```

The job: predict the `???`.

That's it. Everything else in this project is machinery for doing that well, doing it for
people with no history, and being able to say *why*.

---

## The usual way, and where it breaks

The standard approach gives every game its own **embedding** — a list of numbers, say 256
of them, learned during training. Think of it as coordinates in a 256-dimensional space,
where games that get played by similar people end up near each other.

To recommend:

1. Feed the user's history into a model, get back one 256-number vector — "where this user
   is pointing".
2. Compare that vector against **every game's** vector. (The comparison is a dot product:
   multiply pairwise, sum. Bigger = more similar.)
3. Sort, take the top 10.

This works. It's what our **baseline** does, and baselines that work are the hardest to
beat. But it has three problems.

### Problem 1 — the cost grows with the catalog

Step 2 touches every game. 14,624 games means 14,624 comparisons **per request**. We write
that as **O(N)** — cost proportional to catalog size N. At 14,624 it's fine. At 10 million
it isn't.

### Problem 2 — a new game is unreachable

A game released last week has no interactions, so training never saw it, so its 256 numbers
are whatever they were randomly initialised to. It's a random point in space. It will never
be recommended except by accident.

This is **cold start**, and it comes in two flavours we care about separately:

- **New item** ("day-zero item") — a game with zero interactions in training
- **New user** — a person with zero history

Both are real product problems. A store that can't recommend its newest games, and can't
recommend anything to someone who just signed up, has a hole in it.

### Problem 3 — there's no reason available

The model says "game #8821, score 0.93". Ask *why* and there's nothing to say. The 256
numbers are not interpretable. You can invent a plausible-sounding reason afterwards, but
you'd be making it up.

---

## What we do instead

Give every game a short **address** made of four numbers:

```
Hollow Knight   →  (12, 45, 200, 1)
Ori             →  (12, 45, 187, 0)
Blasphemous     →  (12, 45, 203, 2)
Forza Horizon   →  (41,  3,  88, 0)
```

These aren't ID numbers. They're derived from what the game **is** — its title, genre,
platform and description. Similar games get similar addresses, **sharing the leading
numbers**.

Like a postcode. `SW1A 1AA` and `SW1A 2AA` are both in Westminster; the shared `SW1A` tells
you that without a lookup table. Here, the shared `(12, 45)` tells you Hollow Knight, Ori
and Blasphemous are in the same neighbourhood — hand-drawn 2D exploration platformers.

These addresses are called **semantic IDs** — "semantic" because they come from meaning
(the game's description) rather than from an arbitrary counter. How they're built is
[the next document](02-semantic-ids.md).

Then we train a language model to **say the address out loud**:

```
input:   "user played (12,45,200,1) then (12,45,187,0) then (33,2,91,0)"
output:  "(12, 45, 203, 2)"
```

It emits four tokens. That's the recommendation. Look up the address, get Blasphemous.

This is what "**generative** recommendation" means, and it's the phrase in the project's
one-sentence description: *recommends a game by generating it — emitting four semantic-ID
tokens rather than scoring a candidate list*.

---

## Why that's worth doing

Look at the three problems again.

**Problem 1 — cost.** Emitting four tokens costs the same whether the catalog has 14,624
games or 10 million. The model never looks at a list of candidates; it just speaks. That's
**O(1) in catalog size**, and it's a Tier 1 claim.

(Honest caveat: at 14,624 items a matmul is already fast, and beam search has real fixed
overhead. So the interesting measurement isn't "which is faster today" — it's **where the
two curves cross**.)

**Problem 2 — new games.** A game released last week has a description. Run that
description through the same machinery that made every other address, and it gets an
address — one that lands next to genuinely similar games, because the address comes from
meaning. No retraining. It's recommendable within seconds. That's the strongest Tier 1
claim, and it's the thing the usual approach *structurally cannot do*: there is no
embedding row for a game that was never trained on.

**Problem 3 — reasons.** This is the one the project actually cares about. When the model
recommends `(12, 45, 203, 2)` and the user's library contains `(12, 45, 200, 1)`, those
share the first two numbers. That's not a story invented afterwards — it's the structure
the model actually used:

> *Blasphemous shares the first 2 semantic-ID codes (12·45) with Hollow Knight and Ori in
> your library — a cluster of 37 hand-drawn 2D exploration platformers.*

An item-ID model has no equivalent. There is no shared anything between two arbitrary
256-number vectors that you can point at and name.

---

## The honest part

Three things are worth knowing before you get attached to the idea.

**It might not win on accuracy.** A peer-reviewed follow-up paper (LIGER) found that on
small academic benchmarks, plain dense retrieval *beat* the generative approach on
Recall@10 — **including on Steam, our exact dataset (0.201 vs 0.190)**. Our catalog is
small. The expected result is that generation loses a little on raw accuracy and wins on
cold start, speed and explainability. The project is set up to report that honestly rather
than bury it — every claim in [`02_CLAIMS.md`](../../02_CLAIMS.md) has a stated **kill
condition**, and the accuracy claim is phrased as *"what does generation cost"* rather than
as a predicted win.

**Cold start isn't automatic.** The same paper found the generative model scoring **0.0**
cold-start Recall@10 on three datasets. Not because the addresses were bad — because of how
the model searches. An unseen game's probability never got high enough to enter the search
at all. The fix is a hybrid — dense retrieval fused with the generative lane — and it's a
planned stage, not an optional extra.

**"Explains itself" needs proving.** An explanation that sounds good isn't the same as one
that's grounded. The sharp test is **counterfactual sensitivity**: swap the evidence for a
different game and see whether the explanation actually changes. If it barely moves, it was
a template all along.

---

**Next:** [Semantic IDs](02-semantic-ids.md) — how a game description becomes four numbers.
