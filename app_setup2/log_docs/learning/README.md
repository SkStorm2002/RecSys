# Learning

*The conceptual material, written to be read cold. If the project docs aren't fresh in your
head, start here rather than in the code.*

Two aims for this folder:

1. **Understand each component well enough to defend it in an interview** — not just to have
   run it.
2. **Give the teacher skill something real to work from** when you have a question.

---

## Reading order

**[foundations/](foundations/)** — project-wide concepts. Read once; they apply everywhere.

1. [The problem we're solving](foundations/01-the-problem.md) — what a recommender does, the
   three walls the standard approach hits, and what "generating" a recommendation means.
2. [Semantic IDs](foundations/02-semantic-ids.md) — the central idea. How a game description
   becomes four numbers, what RQ-VAE actually does, and why the leading numbers are a
   *reason* you can point at.
3. [The lanes](foundations/03-the-lanes.md) — SID-LLM vs SASRec vs popularity vs fusion,
   and the one ablation that decides whether "semantic" means anything.
4. [How we measure](foundations/04-how-we-measure.md) — Recall, NDCG, MRR, coverage, Gini.
   Why sampled negatives are a trap. How cold start is tested without leaking.
5. [Glossary](foundations/05-glossary.md) — every term, one or two lines. Look things up here.

**`<component>/`** — one folder per pipeline stage, written as that stage is built.

- [**data_prep/**](data_prep/NOTES.md) — stage 01, **function by function** in the order
  `prepare()` runs them. Why the 5-core must iterate, why positions get recomputed, and the
  day-zero holdout trap that turns an untested claim into a confident 0.0.
  ([quiz](data_prep/QUIZ.md))
- [**evaluation/**](evaluation/NOTES.md) — the harness, **function by function**, built before any
  model. Why sampled negatives are invalid rather than merely noisy, what multi-target users
  break, and what a p-value is worth at n = 158,685. ([quiz](evaluation/QUIZ.md))

Both NOTES files carry a **"what breaks if you change X"** table — the coupling map you will
actually want three weeks from now.

| file | what it is |
|---|---|
| `NOTES.md` | how the component works, and **why it's built that way** — including what was tried and rejected |
| `QUIZ.md` | the questions an interviewer would ask about it, with answers |

A phase isn't done until its folder exists. That rule is in
[`00_SCOPE.md`](../00_SCOPE.md) §8 alongside "it runs" and "the tests pass", deliberately —
a component you can run but can't explain isn't finished.

---

## How this differs from the project docs

| | |
|---|---|
| [`00_SCOPE.md`](../00_SCOPE.md) etc. | **what** we're building and **what** we claim |
| `learning/` | **why** it works, explained from first principles |

The project docs assume you want a decision. These assume you want to understand something.
