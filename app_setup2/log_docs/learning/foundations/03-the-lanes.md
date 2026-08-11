# 3 · The lanes

*A "lane" is one model producing one ranked top-10, run on identical inputs so the columns
are comparable. Three of them answer the research question; a fourth, **fusion**, exists
because one of the claims does not survive without it.*

In code these are the four values of `Lane` in
[`core/types.py`](../../../src/gamerec/core/types.py). The pipeline that produces each is
described in [`00_SCOPE.md`](../../00_SCOPE.md) §4.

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
recommend what the user already owns" is a rule every lane obeys, and it is easy to get
wrong precisely because the floor looks like it has no personalisation to apply.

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
         dot product against ALL 14,624 item vectors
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

**The mistake we're fixing.** The previous build compared a baseline at `d=64, layers=2`
against a semantic variant at `d=256, layers=4`. The semantic one won — but it was **four
times bigger**. That's a **capacity confound**: you can't tell whether the win came from
semantic IDs or from simply having more parameters. We run the 2×2 grid so the confound is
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
| free-text input | can't read it | *could* read it — it's a language model (Tier 2, deferred) |
| a reason to offer | none available | shared prefix with your library |

That last column is why one model could serve several of the product's entry points — cold
start, sequence continuation, and free-text intent — as different *prompt shapes* over the
same token language, where the previous build needed three separate mechanisms (genre
centroids, SASRec scoring, and a sentence encoder). Only sequence continuation is in the
current scope; the other two are deferred, and the unification is a possibility rather than
a claim until they exist.

---

## Lane 4 · Fusion — not a convenience, a load-bearing part of a claim

**What it does.** FAISS similarity search over the content embeddings, plus co-visitation
counts ("people who played X also played Y"), merged with the SID-LLM's beam output.

**Why it exists, and why this is not padding.** LIGER measured TIGER-style generative
retrieval scoring **0.0 cold-start Recall@10** on three datasets, Steam among them. Not
because the addresses were wrong — because an unseen game's generation probability never
gets high enough to enter the beam search at all. It is never *considered*, so it can never
be recommended.

That means the day-zero claim — the strongest thing this project has to say — reads 0.0
without a fusion path. Fusion is the documented fix, and it is scheduled as stage 7 rather
than treated as an optional extra.

So fusion **is** claim-bearing, and the results tables report **both** numbers: raw
generative and fused. The gap between them is itself the finding, because it locates the
failure in the *decoding* rather than in the semantic IDs — which is exactly what LIGER
concluded.

---

## Why show the lanes side by side

Because the product screen and the results table are the same comparison. If the SID-LLM's
column visibly differs from SASRec's, you're looking at the research question live. If
they're identical, something is wrong and you want to see that too.

Each lane carries its own items *and* its own measured latency together, so a lane's timing
can never get shown next to another lane's results — the mistake that makes a latency claim
quietly meaningless.

The UI arrives at phase 4, when popularity and SASRec are real. SID-LLM's column appears at
phase 5 and fusion's at phase 7. It is never built against a stub — that is the specific
mistake this project restarted to avoid.

---

## The comparison that decides whether any of this means anything

**Semantic IDs vs random hierarchical IDs, identical capacity, identical everything else.**

Take the same 4-token structure, the same vocabulary size, the same model — but assign the
codes **at random** instead of deriving them from game descriptions.

If random codes perform just as well, then the benefit was never about *meaning*. It was
about **tokenization**: replacing 14,624 rare item IDs with ~1,000 frequently-seen shared
tokens, which is easier for a model to learn regardless of what the tokens signify.

And if that's the story, the day-zero claim collapses with it — because a *random* code
cannot be assigned to a brand-new game from its description. There'd be nothing to compute
it from. The cold-start advantage exists **only** if the codes carry meaning.

That's why this runs as **Tier 0**, before the other claims rather than after: it's the one
experiment that can invalidate the premise, so we want its answer early.

Published results say semantics do win (TIGER's own table: Recall@5 of 0.0296 for semantic
IDs vs 0.0072 for random, on Amazon Beauty). But that's their data, not ours, and the
result is reported here whichever way it lands.

---

**Next:** [How we measure](04-how-we-measure.md).
