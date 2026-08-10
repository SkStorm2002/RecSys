# 3 · The three lanes

*A "lane" is one model producing one ranked top-10. We run three side by side, on identical
inputs, and show them next to each other in the UI. This document says what each one is and
why all three exist.*

In code these are the `LaneId` values in
[enums.py](../../src/recsys/contracts/enums.py).

---

## Lane 1 · Popularity — the floor

**What it does.** Count how many interactions each game had in the training data. Sort
descending. Return the top 10. Same answer for everyone.

**Why it exists.** It's the *floor* — the score you get for doing nothing intelligent. If a
sophisticated model can't beat "just show everyone the most popular games", the
sophistication bought nothing.

This is not a formality. A famous paper (Ferrari Dacrema et al., RecSys 2019, best paper)
reproduced 12 neural recommenders and found **11 of them could be beaten by simple methods**
like nearest-neighbour heuristics. The field has a track record of publishing wins over
weak baselines. So the floor is a first-class lane in our type system, not a footnote — it
is structurally impossible to quietly omit it from a results table.

**One detail that surprises people:** the popularity lane still refuses to recommend games
already in your library. It's unpersonalised in *scoring*, not in *filtering* — "never
recommend what the user already owns" is a rule every lane obeys. (The first version of our
test for this got it wrong and had to be fixed.)

---

## Lane 2 · item-ID SASRec — the baseline

**What SASRec is.** **S**elf-**A**ttentive **S**equential **Rec**ommendation. A transformer
— same family of architecture as a language model — but instead of reading a sequence of
words it reads a sequence of item IDs.

```
input:   [Hollow Knight] [Celeste] [Ori]
         each one looked up in a table of learned vectors
              ↓
         transformer layers (self-attention)
              ↓
output:  one vector = "where this user is pointing"
              ↓
         dot product against ALL 26,000 item vectors
              ↓
         sort → top 10
```

"Self-attentive" refers to **attention**: when processing your history, the model learns
how much each past game should influence the prediction. Your most recent game usually
matters more than one from three years ago — but not always, and attention lets the model
learn when.

**Why it's the baseline and not a strawman.** SASRec is a genuinely strong, widely used
method. Beating it is a real result. But it inherits all three problems from
[document 1](01-the-problem.md): O(N) scoring, no path to new items, no reason to give.

**The v1 mistake we're fixing.** v1 compared a baseline at `d=64, layers=2` against a
semantic variant at `d=256, layers=4`. The semantic one won — but it was **four times
bigger**. That's a **capacity confound**: you can't tell whether the win came from semantic
IDs or from simply having more parameters. v2 runs the full 2×2 grid so the confound is
visible and resolved rather than hidden.

---

## Lane 3 · SID-LLM — the primary recommender

**What it is.** A small language model (Qwen3) with the semantic-ID codes added to its
vocabulary as new tokens. It reads the user's history as SID tokens and **generates** the
next game's four-token address, using trie-constrained beam search
([document 2](02-semantic-ids.md) has the mechanics).

**Why it's "primary".** It's the thing the project is actually about. The other two lanes
exist to give it something honest to be measured against.

**What makes it different in kind, not just degree:**

| | SASRec | SID-LLM |
|---|---|---|
| how it produces top-10 | scores all N items, sorts | generates 4 tokens, 20 beams |
| cost vs catalog size | O(N) | O(beam × 4) — **independent of N** |
| a game with zero training interactions | random vector, unreachable | gets an address from its description |
| free-text input | can't read it | reads it — it's a language model |
| a reason to offer | none available | shared prefix with your library |

That last column is why one model can serve all three of the product's entry points — cold
start, sequence continuation, and free-text intent — as three *prompt shapes* over the same
token language. v1 needed three separate mechanisms for that (genre centroids, SASRec
scoring, and a sentence encoder). The unification is itself one of the claims.

---

## Why show all three in the UI at once

Because the product screen and the results table are the same comparison. If the SID-LLM's
column visibly differs from SASRec's, you're looking at the research question live. If
they're identical, something is wrong and you want to see that too.

It's baked into the types: `RecResponse` holds a tuple of `LaneResult`, each with its own
items and its own measured latency. The UI can't accidentally show one lane's timing next
to another's items, because they're not separable.

There's a fourth `LaneId`, **RETRIEVAL** — FAISS similarity search plus co-visitation,
fused. It isn't a claim-bearing lane; it's the always-available fast path, useful when the
LLM has nothing to condition on. It's kept clearly separate so it never gets mistaken for a
result.

---

## The comparison that decides whether any of this means anything

The problem statement calls it mandatory, and it's worth understanding why.

**Semantic IDs vs random hierarchical IDs, identical capacity, identical everything else.**

Take the same 4-token structure, the same vocabulary size, the same model — but assign the
codes **at random** instead of deriving them from game descriptions.

If random codes perform just as well, then the benefit was never about *meaning*. It was
about **tokenization**: replacing 26,000 rare item IDs with 793 frequently-seen shared
tokens, which is easier for a model to learn regardless of what the tokens signify.

And if that's the story, claims C3 and C4 collapse — because a *random* code cannot be
assigned to a brand-new game from its description. There'd be nothing to compute it from.
The cold-start advantage exists only if the codes carry meaning.

Published results say semantics do win (TIGER's own table: Recall@5 of 0.0296 for semantic
IDs vs 0.0072 for random, on Amazon Beauty). But that's their data, not ours, and the
result is reported here whichever way it lands.

---

**Next:** [How we measure](04-how-we-measure.md).
