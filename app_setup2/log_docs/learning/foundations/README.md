# Foundations

*Project-wide concepts, in plain English. Read once; they apply to every component.*

Written for the case where [`00_SCOPE.md`](../../00_SCOPE.md) and
[`02_CLAIMS.md`](../../02_CLAIMS.md) aren't fresh in your head. Nothing here assumes prior
knowledge — every technical term is defined the first time it appears.

---

1. **[The problem we're solving](01-the-problem.md)**
   What a recommender does, why the standard approach hits three walls, and what
   "generating" a recommendation means. Start here.

2. **[Semantic IDs](02-semantic-ids.md)**
   The central idea. How a game description becomes four numbers, what RQ-VAE actually
   does, and why the leading numbers are a *reason* you can point at.

3. **[The lanes](03-the-lanes.md)**
   SID-LLM (primary) vs item-ID SASRec (baseline) vs popularity (floor), plus fusion — which
   exists because the day-zero claim reads 0.0 without it. And the one ablation that decides
   whether "semantic" means anything.

4. **[How we measure](04-how-we-measure.md)**
   Recall@10, NDCG, MRR, coverage, Gini. Why sampled negatives are a trap. How cold start
   is tested without leaking. What each claim needs to survive.

5. **[Glossary](05-glossary.md)**
   Every term, one or two lines each. Look things up here.

---

## The 60-second version

Games get short **addresses** — four numbers derived from their description, so similar
games share leading numbers, like postcodes. A language model is trained to **say the
address** of the game you should play next, rather than scoring all 14,624 candidates.

Three payoffs: cost doesn't grow with the catalog; a game released yesterday gets an address
from its description alone and is instantly recommendable; and the shared prefix is a
**reason you can audit** — *"shares the first 2 codes with Hollow Knight in your library."*

That third one is what the project is actually about. Everything else is the machinery for
making it measurable, and for being honest about whether it worked.
