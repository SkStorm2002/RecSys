# 02 · Claims

*Every claim, its metric, and the result that would kill it. A claim without a kill condition is
marketing.*

**Status:** all slots empty. Nothing measured yet.
**Last updated:** 2026-08-11

---

## The thesis

> Semantic IDs buy three things item-ID models cannot have — **day-zero items**, **constant-time
> retrieval**, and **an auditable reason** — at an accuracy cost we measure honestly rather than hide.

Note the shape of that sentence. It does not claim generative retrieval is more accurate. The
published evidence at our scale says it probably is not, and a claim we expect to lose is not worth
building a project around.

---

## Tier 0 · The validity gate

**Runs first among the claims, because it can invalidate the rest.**

### T0 — Do the addresses actually mean anything?

Rebuild the SID-LLM with the same 4-token structure, the same vocabulary size, the same model, the
same training budget — but with the codes **assigned at random** instead of derived from game text.

- **Metric:** NDCG@10 and Recall@10, semantic vs random, full catalog.
- **Confirmed if** semantic beats random by a margin whose bootstrap CI excludes zero.
- **Killed if** random ties or wins.

**Why this is the gate and not a footnote.** If random codes do just as well, the benefit was never
about *meaning* — it was about **tokenization**: replacing 11,667 rare item IDs with ~1,024
frequently-seen shared tokens is easier for a model to learn regardless of what those tokens signify.

And if that is the story, the day-zero claim collapses with it, because you cannot compute a *random*
code from a new game's description. There is nothing to compute it from. Tier 1's second and the whole
of stage 9 would need re-scoping.

**Prior:** TIGER's own table reports Recall@5 of 0.0296 for semantic IDs vs 0.0072 for random on
Amazon Beauty. That is their data, not ours. We report ours whichever way it lands.

---

## Tier 1 · The four that carry the thesis

### T1.1 — What does generation cost in accuracy?

- **Metric:** Recall@10, NDCG@10, MRR@10, Recall@20 — **full catalog**, both splits (LOO and
  temporal), bootstrap CIs, paired Wilcoxon vs SASRec.
- **Reported either way.** This is a measurement, not a bet.
- **Context for reading the result:** LIGER measured dense retrieval beating TIGER on Steam,
  Recall@10 0.201 vs 0.190 — at our scale, on our dataset. A small negative gap is the expected
  outcome and is not a failure of the project.
- **The result that *would* be a problem:** SID-LLM trailing the **popularity floor**. That would
  mean something is broken, not that generation is costly.

| model | R@10 | NDCG@10 | MRR@10 | R@20 | coverage | Gini |
|---|---|---|---|---|---|---|
| popularity | | | | | | |
| item-ID SASRec (d=256, L=4) | | | | | | |
| **SID-LLM (beam=20)** | | | | | | |
| SID-LLM + dense fusion | | | | | | |

### T1.2 — Are day-zero games recommendable?

The claim item-ID models structurally cannot contest.

- **Protocol:** hold out games with **zero** training interactions, carved out *before any embedding
  is computed*. After training, inject them: description → frozen encoder → frozen RQ-VAE → address
  → trie. No retraining, no new parameters. Measure Recall@10 on held-out interactions involving them.
- **Baseline scores at the random floor by construction** — a never-seen game has randomly
  initialised coordinates. That is the point.
- **Killed if** SID-LLM recall on day-zero items ≈ the random floor.
- **Known hazard, budgeted for:** LIGER measured raw generative retrieval at **0.0** cold-start
  Recall@10 on three datasets including Steam — not because the addresses were wrong, but because an
  unseen game's generation probability never clears the threshold to enter the beam. Dense fusion is
  the documented fix and is in scope (stage 7), not an optional extra. We report **both** the raw
  generative number and the fused number, because the gap between them is itself the finding.

| split | model | R@10 | NDCG@10 |
|---|---|---|---|
| day-zero items | popularity | | |
| day-zero items | item-ID SASRec | | |
| day-zero items | SID-LLM (raw) | | |
| day-zero items | SID-LLM + fusion | | |

### T1.3 — Are the explanations grounded, or decorative?

- **Faithfulness:** decompose each explanation into atomic claims; check each against a field in the
  evidence payload; report the fraction supported. LLM-as-judge, plus human rating on n=100.
- **Counterfactual sensitivity:** swap the evidence for a different candidate and regenerate. If the
  explanation barely changes, it is a template wearing a costume.
- **Killed if** counterfactual sensitivity is low. This is the sharpest test in the project and the
  one most systems quietly fail.
- **Caveat we state out loud in any writeup:** these explanations are faithful to the *evidence
  payload*, not to the model's internal computation. They are auditable post-hoc rationalisations —
  useful and testable, but not mechanistic interpretability.
- **Second caveat:** LLM-as-judge is a proxy metric, sensitive to judge model and prompt. It is
  cross-checked against human ratings on a sample, never reported alone.

| metric | value |
|---|---|
| faithfulness rate (judge) | |
| faithfulness rate (human, n=100) | |
| counterfactual sensitivity | |

### T1.4 — Is cost flat in catalog size?

- **Metric:** ms/query against catalog size — real Steam (11,667) → a padded catalog (~30k) → a
  synthetic 100k catalog. Both models, p50 and p95.
- **Expectation:** SASRec is O(N) — a matmul over every item. SID-LLM is O(beam × 4 decode steps),
  independent of N.
- **Killed if** the SID-LLM curve slopes with N.
- **The honest caveat:** at 11,667 items a matmul is *fast*, and beam search has real fixed
  overhead. The interesting number is not "which is faster today" — it is **where the curves cross**.
  We report the crossover point, not a bare win.

| catalog size | SASRec p50 / p95 | SID-LLM p50 / p95 |
|---|---|---|
| 11,667 (real) | | |
| ~30,000 (padded) | | |
| 100,000 (synthetic) | | |

---

## Tier 2 · Named, dated, not scheduled

Real work. Out of the current build. Recorded so that "we chose not to" stays distinguishable from
"we forgot".

- **New-user cold start** — genres only, no history. NDCG@10 against their real first interaction
  plus genre-precision@10. Cheap on Steam given its 22 native genres; deferred only because it needs
  the cold-start SFT task.
- **Free-text intent** — `history + "open world story mode" → address`, against an encoder-only
  comparison arm. Deferred because it has the worst machinery-to-insight ratio in the original spec:
  an extra SFT task, synthetic intent strings, leak verification and a judge harness, for a metric
  that is semi-circular by construction (the intent string is generated from the target's own
  attributes).
- **Supervision scaling curve** — synthetic sequences from a known latent process, sweeping
  examples-per-item across {0.7, 2, 5, 20, 50}, with the real dataset located on the curve. Turns the
  previous build's `0.72 examples per item` failure into a characterised property of the method.
  **Trap to avoid if it is ever built:** if the synthetic sequences are generated using genre
  coherence or content embeddings, semantic structure has been written into the labels and a
  semantic-ID model wins by construction. The experiment would be unfalsifiable and any competent
  reviewer would spot it immediately.

---

## Rules that apply to every number on this page

1. **Full catalog, always.** No sampled negatives anywhere (Krichene & Rendle, KDD 2020 — sampled
   metrics do not preserve relative statements between models, not even in expectation).
2. **No claimed win without p < 0.05** on a paired test across per-user scores, plus a bootstrap CI.
3. **Both splits reported** — leave-one-out for comparability with published numbers, temporal for
   honesty and for anything cold-start. Disagreement between them is a finding, not an error.
4. **Beyond-accuracy metrics reported alongside accuracy** — coverage, Gini, mean popularity rank. A
   model that only surfaces hits is not doing the job here, whatever its NDCG says.
5. **A result that kills a claim gets reported as prominently as one that confirms it.**
