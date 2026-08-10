# Learning

Two kinds of material here.

## `foundations/` — read these once, they apply to the whole project

Plain-English explanations of the ideas the problem statement assumes you already know.
No code, no jargon left undefined. Start here if any component's notes feel like they're
speaking a different language.

1. [The problem we're solving](foundations/01-the-problem.md) — what a recommender is, why
   the usual approach hits a wall, and what "generating" a recommendation means
2. [Semantic IDs](foundations/02-semantic-ids.md) — the central idea. What RQ-VAE is,
   how a game gets a 4-number address, and why the address is a *reason*
3. [The three lanes](foundations/03-the-three-lanes.md) — SID-LLM vs item-ID SASRec vs
   popularity, and why we run all three side by side
4. [How we measure](foundations/04-how-we-measure.md) — Recall@10, NDCG, cold start, and
   why "sampled negatives" is a trap
5. [Glossary](foundations/05-glossary.md) — every term, one line each

## `<component>/` — one folder per rung of the ladder

- `NOTES.md` — the dense version: design rationale, tradeoffs, gotchas
- `QUIZ.md` — interview questions with model answers
- `explained/` — the unhurried version, when `NOTES.md` moves too fast

Built so far:

- **[C0 · Contracts](C0-contracts/)** — the seam every other component plugs into
  ([explained](C0-contracts/explained/))
- **[C1 · UI shell](C1-ui-shell/)** — design system, components, typed state, a running
  app on the stub ([explained](C1-ui-shell/explained/))
