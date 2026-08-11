# Evaluation harness — quiz

*The questions an interviewer would ask about how you measured things. These are the ones
that separate "I ran the metrics" from "I know what the metrics do".*

---

### 1. Why did you build the eval harness before any model?

An evaluation written after the models is grading your own homework — you have already seen the
numbers, so every choice (which K, which split, whether to filter seen items) gets made with a
thumb on the scale, and none of it feels like cheating at the time.

The previous attempt at this project reported sampled-negative Hit@10 numbers that could not
support the conclusions drawn from them. Ordering is the cheapest defence against that.

---

### 2. What's wrong with sampling 100 negatives instead of ranking the full catalog?

Krichene & Rendle (KDD 2020) showed sampled metrics **do not preserve the relative ordering of
models, not even in expectation**. So "model A beats model B" measured on sampled negatives is
not evidence that A beats B on the real task — the comparison is simply invalid, not merely
noisy.

At 14,624 items full scoring is one matmul, so there is no cost argument. `evaluate.py` refuses
to run if `eval.full_catalog` is false — a tripwire, not a knob.

---

### 3. Your temporal split has users with 185 correct answers. What does that break?

Any metric that assumes one target. Specifically:

- **Recall@10 acquires a ceiling** — 10 correct answers is the most a top-10 can hold, so a user
  with 20 targets caps at 0.5 no matter how good the model is.
- **NDCG needs the right IDCG** — normalise by `min(n_targets, K)` positions, not by 1.

NDCG is the headline metric on the temporal split precisely because it normalises correctly.

**The way to demonstrate you know this:** the oracle instrument reads NDCG@10 = 1.000 on both
splits but Recall@10 = 0.992 on temporal. That gap is the ceiling, measured.

---

### 4. You filter items the user has already seen. Doesn't that risk hiding the answer?

Yes, in general — and it would make those users unwinnable, which reads as model weakness rather
than as a harness bug.

Here it is safe, and I measured it rather than assuming: **zero targets in either split appear in
that user's training history**, because Steam permits one review per user per game so an item
cannot recur in a sequence. It is the same fact that made consecutive-dedupe remove 1 row out of
1.9 M in preprocessing.

That is recorded as a *corpus property* in the code, not a general truth. On most e-commerce data
items do repeat and this would need re-thinking.

---

### 5. You have both a bootstrap CI and a Wilcoxon test. Isn't that redundant?

No — they answer different questions. The CI is about the **size** of an effect and how precisely
it is known. The test is about the **existence** of an effect. `significant` requires both:
p < 0.05 *and* a CI excluding zero.

---

### 6. With 158,685 users, what is a p-value actually worth?

Very little on its own. At that n almost any difference clears p < 0.05 — a 0.001 NDCG gap will
come back at p ≈ 1e-40 and mean nothing practically.

**At this scale the confidence interval is the informative output and the p-value is a floor.**
The generated report says so above the comparisons table, because a reader who sees a tiny p and
stops reading has learned the wrong thing.

---

### 7. What does the bootstrap resample — users or interactions?

**Users.** They are the independent observations. Resampling interactions would treat one user's
185 temporal targets as 185 independent facts about the model and produce an interval far too
narrow.

---

### 8. Wilcoxon drops tied pairs. Is that a problem?

It is correct — users where both lanes scored identically (usually both missing) carry no
evidence about which lane is better, and counting them would drag the test toward "no difference"
regardless of the truth.

But with sparse ranking metrics *most* users tie, so the test is effectively running on a small
subset of the data. That is why `n_ties` is reported in every comparison: the dilution should be
visible rather than assumed.

---

### 9. No model exists yet. How do you know the harness is correct?

By measuring things whose answer is arithmetic:

- **Oracle** places every target the top-K can hold, first. NDCG@10 must read exactly 1.000.
- **Random** draws uniformly from unseen items. Recall@10 must land near k/N ≈ 0.00068.

Neither is a baseline; they are instruments. The popularity floor is the first real lane.

---

### 10. Did the instruments actually catch anything?

Two bugs, both of which would have produced plausible numbers rather than crashing.

**`max_seq_len` truncated the wrong end.** It filtered on `rev_position`, which counts from the
end of the full sequence including test rows — so it dropped one item too many on leave-one-out,
and a per-user-varying number on the temporal split, where a history ends wherever the global
cutoff falls.

**The oracle was not an oracle.** It placed one target at rank 1, which reads NDCG 1.000 on
leave-one-out and **0.724** on temporal. 0.724 looks like a strong-model result, not a broken
ruler — and the single-target fixture could never have caught it. That is the argument for having
a multi-target test rather than one fixture.

---

### 11. Why is a "lane" a plain callable rather than an interface?

Because there is one real implementation per lane and no reason to freeze an interface before the
second one exists. Freezing a 14-method Protocol before any model existed is the specific
decision that stalled the previous attempt at this project.

A lane is `(task, k) -> ranked item ids`. Score-based lanes (popularity, SASRec, dense) go through
`rank_by_score`, which masks seen items in one place. Generative lanes produce a ranked list
directly from beam search and skip it.

---

### 12. Why keep `per_user.parquet` instead of just the aggregates?

So a significance test can be re-run, or a new comparison added, without re-scoring anything. The
per-user vectors are the raw material for every paired test, and re-deriving them means re-running
the models.

It is also the honest artifact: aggregates can be recomputed from it, so anyone can check the
summary rather than take it.

---

### 13. What is the harness still missing?

- The **day-zero slice** (`restrict_to_items`) is built and unit-tested but no real lane has run
  through it.
- **Per-band day-zero recall** — stage 01 stratified the holdout into 4 popularity bands for
  exactly this, and the harness does not yet group by them.
- **Latency** for the constant-time claim is not here; it belongs with the serving path.
- Most importantly: **no model has been evaluated.** Every number so far is an instrument reading.
