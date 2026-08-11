# Evaluation — the code, function by function

*Stage 06's code, written in phase 1. What each function does, why it is written that way, and
the order they run in.*

| you want | read |
|---|---|
| what the metrics **mean** | [`04-how-we-measure.md`](../foundations/04-how-we-measure.md) |
| **this** — how the code works | you are here |
| interview recall | [`QUIZ.md`](QUIZ.md) |

> **Written before any model exists.** An evaluation built after the models is grading your own
> homework — you have already seen the numbers, so every choice gets made with a thumb on the
> scale. The cost of that ordering is that a harness with nothing to measure is easy to get
> subtly wrong. §6 is the two bugs that proves.

---

## 0 · The module boundary

Five files. The line is **what each one is allowed to know about**.

```
metrics.py     the MATH        numpy only. Knows nothing about splits,
     |                         lanes, files, or Steam.
     v
protocols.py   the TASK        builds EvalTask from 01_prep.
     |                         The single definition of "what we are asking."
     v
reference.py   the RULER       oracle + random. Answers known in advance.
     |
     v
stats.py       the STATISTICS  bootstrap CI + paired Wilcoxon.
     |
     v
report.py      the ASSEMBLY    score every lane, compare, write 3 artifacts.
```

**Why `protocols.py` exists at all.** The task could be rebuilt inside each lane. It is not,
because two lanes scored against subtly different ground truth produce a comparison that **is not
a comparison** — and nothing downstream can detect it. Building it once is the whole defence.

| module | LOC | tests |
|---|---|---|
| [`metrics.py`](../../../src/gamerec/evaluation/metrics.py) | 150 | 25 |
| [`protocols.py`](../../../src/gamerec/evaluation/protocols.py) | 199 | 21 |
| [`stats.py`](../../../src/gamerec/evaluation/stats.py) | 159 | 12 |
| [`reference.py`](../../../src/gamerec/evaluation/reference.py) | 91 | (via protocols) |
| [`report.py`](../../../src/gamerec/evaluation/report.py) | 216 | (via protocols) |
| [`scripts/evaluate.py`](../../../scripts/evaluate.py) | 152 | — |

---

## 1 · Function lookup

**● = full entry below.**

| | function | module | does |
|---|---|---|---|
| ● | `load_task` | protocols | `01_prep/` → `EvalTask` (users, histories, targets) |
| ● | `EvalTask.mask_seen` | protocols | hide the user's history before ranking |
| | `rank_from_scores` | protocols | score vector → top-K ids, pads the illegal |
| | `restrict_to_items` | protocols | narrow targets to the day-zero set |
| | `day_zero_items` | protocols | read the 400 ids from `splits.json` |
| ● | `hits_matrix` | metrics | the one boolean matrix everything derives from |
| ● | `ndcg_at_k` | metrics | **the headline metric** — normalised by the ideal |
| ● | `recall_at_k` | metrics | fraction found — and its ceiling |
| | `mrr_at_k` | metrics | reciprocal rank of the **first** hit |
| | `coverage` / `recommendation_gini` / `mean_popularity_rank` | metrics | beyond-accuracy |
| ● | `bootstrap_ci` | stats | effect **size** — how precisely we know a number |
| ● | `compare` | stats | effect **existence** — paired Wilcoxon + CI |
| ● | `oracle_ranking` / `random_ranking` | reference | **the instruments** |
| | `random_floor` | reference | analytic `k/N` |
| | `rank_by_score` | report | scorer → predictions, masking in one place |
| | `score_lane` | report | predictions → per-user frame + summary |
| | `compare_lanes` | report | every lane vs a baseline, paired on `user_id` |
| | `write_report` | report | `per_user.parquet` · `results.json` · `report.md` |

---

## 2 · The run, step by step

`main()` in [`scripts/evaluate.py`](../../../scripts/evaluate.py). Five steps per split.

```
load_task()  ->  LANES[lane]()  ->  score_lane()  ->  compare_lanes()  ->  write_report()
   the task       predictions       per-user scores    paired stats        3 artifacts
```

---

### 1 · `load_task()` ●

`protocols.py` · 7 tests &nbsp;|&nbsp; loo: **158,685 users / 158,685 targets** · temporal: **74,528 / 183,783**

```python
history_roles = [TRAIN, VAL] if (include_val_in_history and split == "loo") else [TRAIN]
history = seq[seq[role_col].isin(history_roles)]
targets = seq[seq[role_col] == TEST]
...
histories.append(seen[-max_seq_len:] if max_seq_len is not None else seen)
```

Returns an `EvalTask`: `user_ids`, `histories` (per-user, iterable), `target_users` /
`target_items` (flat, vectorisable), `n_items`, `item_popularity`.

**Validation is included in the LOO history.** At test time the model is allowed to have seen it —
withholding it would score the model on a history that never exists in deployment.

**Day-zero rows are absent from every history by construction** — they carry the role
`holdout_excluded`, which is in neither list. They still appear as targets. That is the point.

> **Trap, and it was a real bug.** Truncation happens on the **history array**, not by filtering
> `rev_position < max_seq_len`. `rev_position` counts from the end of the *full* sequence
> including test rows — so filtering on it drops one item too many on LOO, and a **per-user
> varying** number on temporal, where a history ends wherever the global cutoff falls.
> `test_max_seq_len_keeps_the_most_recent_items`

---

### 2a · `EvalTask.mask_seen()` ●

`protocols.py` · 1 test &nbsp;|&nbsp; sets the user's history to `-inf`

```python
scores[self.histories[row]] = -np.inf
```

Recommending a game someone already owns is not a recommendation. Without this, a lane can bank
most of its top-K on items it already saw the user take.

> **The danger this normally carries.** If a target can also appear in the user's history, masking
> **hides the right answer** and that user becomes unwinnable — a guaranteed miss that reads as
> model weakness.
>
> **Measured on this corpus: zero targets in either split appear in that user's training
> history.** Steam permits one review per user per game, so an item cannot recur in a sequence.
> Same fact that made consecutive-dedupe remove 1 row in stage 01.
>
> This is written in the docstring as a **corpus property, not a general truth**. On most
> e-commerce data items repeat and this needs re-thinking, not re-using.

Called from `rank_by_score`, **one place**, so no lane can forget.

---

### 2b · The lanes

A lane is a plain callable `(task, k) -> ranked item ids`. **Not a Protocol.**

> Freezing a 14-method interface before any model existed is the specific decision that stalled
> the previous attempt at this project. There is one real implementation per lane; extract an
> interface when the second one exists.

| lane kind | path | example |
|---|---|---|
| scores every item | `rank_by_score()` → `mask_seen` → `rank_from_scores` | popularity, SASRec, dense |
| emits a list directly | builds the array itself | SID-LLM beam search |

---

### 3 · `hits_matrix()` ●

`metrics.py` · 4 tests &nbsp;|&nbsp; `(n_users, K)` boolean · **3.2 M lookups in milliseconds**

```python
keys = np.sort(target_users * n_items + target_items)  # pack (user, item)
pred_keys = rows * n_items + predictions
idx = np.clip(np.searchsorted(keys, pred_keys), 0, len(keys) - 1)
hits = keys[idx] == pred_keys
return hits & (predictions != PAD)  # <- mandatory
```

**Everything derives from this one matrix:**

| metric | from `hits` |
|---|---|
| Recall@K | `hits[:, :K].sum(1) / n_targets` |
| NDCG@K | `Σ hits[i]/log₂(i+2)` ÷ ideal |
| MRR@K | `1 / (first True index + 1)` |

Pack-and-binary-search instead of a per-user Python loop or a scipy sparse matrix — no scipy
needed, and it is milliseconds at 158,685 × 20.

> **Trap.** `PAD = -1` packs to a key that **can collide with a real key from the previous user**.
> Hence the final mask.
> `test_padding_never_counts_as_a_hit` · `test_one_users_target_is_not_a_hit_for_another`

---

### 4a · `ndcg_at_k()` ● — the headline metric

`metrics.py` · 6 tests

```python
discount = 1.0 / np.log2(np.arange(2, k + 2))
dcg = (hits[:, :k] * discount).sum(axis=1)

ideal = np.concatenate([[0.0], np.cumsum(discount)])
idcg = ideal[np.minimum(n_targets, k)]  # <- min(targets, k), not 1
return dcg / idcg
```

Rank 1 scores 1.000, rank 10 scores 0.289.

**`min(n_targets, k)` is the whole subtlety.** The ideal ranking puts as many hits in the top slots
as the user actually has answers for. Dividing by 1 instead would make a user with 3 targets
unable to reach 1.0 no matter how perfect the ranking.

> **This is why NDCG is the headline on the temporal split.** It normalises by the best
> *achievable* ranking, so users with 1 target and users with 185 are comparable.
> `test_idcg_uses_min_of_targets_and_k` · four hand-computed value tests

---

### 4b · `recall_at_k()` ● — and its ceiling

`metrics.py` · 4 tests

```python
found = hits[:, :k].sum(axis=1)
return found / n_targets  # denominator is the FULL target count
```

**A user with 20 targets caps at 10/20 = 0.5 at K=10, however good the model is.** That ceiling is
real and deliberate — this is true recall, not a rescaled variant.

The oracle measures it: **NDCG@10 = 1.000 but Recall@10 = 0.993** on temporal. The gap *is* the
ceiling, confirmed rather than asserted.

> `test_recall_denominator_is_the_full_target_count`

**Why this matters here.** The temporal split averages **2.47 targets per user and reaches 185**.
Any metric written assuming a single target silently misreports half the results table.

---

### 5a · `bootstrap_ci()` ● — effect size

`stats.py` · 5 tests

```python
for start in range(0, n_samples, _CHUNK):  # _CHUNK = 50
    idx = rng.integers(0, n, size=(size, n))
    means[start : start + size] = values[idx].mean(axis=1)
low, high = np.quantile(means, [alpha, 1 - alpha])
```

**Resamples users, not interactions.** Users are the independent observations; resampling rows
would treat one user's 185 temporal targets as 185 independent facts about the model and produce
an interval far too narrow.

**Chunked at 50** because the full index matrix would be `1000 × 158,685` = **1.2 GB**, on a
machine that is also holding the artifact.

---

### 5b · `compare()` ● — effect existence

`stats.py` · 7 tests

```python
diff = a - b
n_ties = int((diff == 0).sum())
p_value = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue
ci = bootstrap_ci(diff, ...)
```

```python
@property
def significant(self) -> bool:
    return self.p_value < 0.05 and (self.diff_ci_low > 0) == (self.diff_ci_high > 0)
```

**Both conditions, deliberately.** `p < 0.05` **and** a CI excluding zero. Either alone is a way
to claim a win that is noise.

> **The caveat that matters most at this scale.** With **158,685 paired users** a p-value is
> nearly free — a 0.001 NDCG difference clears p < 0.05 comfortably and means nothing. **The CI is
> the informative output; the p-value is a floor, not the finding.** The generated report says so
> above the table, because a reader who sees `p = 1e-40` and stops has learned the wrong thing.

**Ties are dropped and counted.** Dropping is correct — users where both lanes scored identically
(usually both missing) carry no evidence about which is better. But with sparse ranking metrics
*most* users tie, so the test runs on a small subset. `n_ties` makes that dilution visible.

`compare_lanes` pairs by **`user_id` via an inner join**, not by row order. Two lanes on the same
split *should* have identical user sets — "should" is not a guarantee worth resting a p-value on.
`test_lanes_are_paired_by_user_id_not_row_order`

---

## 3 · The guards

| guard | fires when | why |
|---|---|---|
| `eval.full_catalog` check | the config sets it false | **a tripwire, not a knob** — see below |
| `restrict_to_items` empty | no targets survive a narrowing | an empty target set reports a confident 0.0 |
| `rank_from_scores` `-inf` | a masked item reaches the top-K | pads instead, so no credit for an illegal slot |
| manifest exists | re-running without `--force` | stops a silent overwrite |

**On the full-catalog tripwire.** Krichene & Rendle (KDD 2020) showed sampled metrics **do not
preserve "model A beats model B", not even in expectation** — so a sampled number cannot support
any comparison this project wants to make. It is invalid, not merely noisy. At 14,624 items full
scoring is one matmul, so there is no cost argument and therefore no excuse.

---

## 4 · The instruments ●

`reference.py` · 8 tests &nbsp;|&nbsp; **not baselines — a ruler**

How do you know a harness with nothing to measure is correct? Measure things whose answer is
arithmetic.

| instrument | must read | measured | why that number |
|---|---|---|---|
| `oracle_ranking` | NDCG@10 = **1.000** | **1.00000** both splits | the ideal-ranking normalisation is right |
| `oracle_ranking` | Recall@10 < 1 on temporal | **0.99312** | the ceiling — users with >10 targets |
| `random_ranking` | Recall@10 ≈ `k/N` | **0.00061** / 0.00067 | floor = 10/14,624 = **0.000684** |

Random landed 97 hits where ~108 were expected across 158,685 users; Poisson σ ≈ 10, so **within
1.1σ**. Coverage 1.000 and mean-pop-rank 0.500 are further sanity signals.

```python
# oracle: every target the top-K can hold, first
take = targets[:k]
predictions[row, : len(take)] = take
filler = [i for i in tail if i not in seen][: k - len(take)]  # cannot add a hit
```

> **The random row is also the kill condition for the day-zero claim** — T1.2 dies if SID-LLM
> lands here. Now measured rather than assumed.

The popularity floor is the first **real** lane, in stage 3.

---

## 5 · What breaks if you change X

| change this | effect |
|---|---|
| `eval.k_values` | re-score only — predictions are cached in `per_user.parquet` at max(k) |
| `eval.bootstrap_samples` / `confidence` | CIs shift; point estimates identical |
| `protocol.max_seq_len` | **histories change → every lane must re-rank**. Not a display setting |
| `protocol.splits` | which splits appear; each is independent |
| `01_prep` artifact at all | **everything** — caught by the manifest input hash |
| `eval.full_catalog` | refuses to run |

**The subtle one is `max_seq_len`.** It looks like a display knob and is not: it changes what the
model is allowed to see, so every number moves. It is applied at *read* time here, which is why
stage 01 stores it non-destructively.

---

## 6 · The two bugs the instruments caught

Both produced **plausible numbers**. Neither crashed. This is the argument for building the ruler
before the thing being measured.

**1 · `max_seq_len` truncated the wrong end.** Filtering `rev_position < max_seq_len` counts from
the end of the *full* sequence including test rows — one item too short on LOO, a per-user varying
amount on temporal. Fixed by truncating the history array. Caught by a test asserting the
history's exact contents.

**2 · The oracle was not an oracle.** It placed **one** target at rank 1 and filled the rest,
reading NDCG 1.000 on LOO and **0.724** on temporal.

> 0.724 is the dangerous part. It looks like a plausible strong-model result, not a broken ruler —
> and the single-target fixture could never have caught it. There are now two multi-target tests
> specifically: `test_the_oracle_scores_one_on_ndcg_with_several_targets` and
> `test_recall_hits_its_ceiling_when_targets_exceed_k`.

A third, more mundane: a loop variable named `items` shadowed the items DataFrame, which would
have made `n_items` the last user's history length. That one **raised** rather than lying — the
good case.

---

## 7 · Still missing

- **The day-zero slice is built but unexercised.** `restrict_to_items` + `day_zero_items` narrow a
  task to the 400 held-out games without touching histories or model output. Unit-tested; no real
  lane has run through it.
- **Per-band day-zero recall** — stage 01 stratified the holdout into 4 popularity bands for
  exactly this. The harness carries the band ids but does not group by them yet.
- **Latency** for the constant-time claim (T1.4) is not here; it belongs with the serving path.
- **No model has been evaluated.** Every number above is an instrument reading.
