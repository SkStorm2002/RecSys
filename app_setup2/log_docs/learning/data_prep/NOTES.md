# Data prep — the code, function by function

*Stage 01. What each function does, why it is written that way, and the order they run in.*

| you want | read |
|---|---|
| what the data **is** | [`03_DATA.md`](../../03_DATA.md) |
| **this** — how the code works | you are here |
| interview recall | [`QUIZ.md`](QUIZ.md) |

---

## 0 · The module boundary

Three files. The line between them is **whether a function touches a disk**.

```
protocol.py    the RULES      pure: DataFrame in, DataFrame out
     |                        no paths, no files, no config, no "Steam"
     |                        -> 100% of the trap-catching tests point here
     v
steam.py       the I/O        reads 4 files, calls protocol.py in order,
     |                        writes 4 artifacts
     v
prep_steam.py  the CLI        argparse + provenance stamp. 67 lines.
```

**Why this line and not another.** The rules are the part that can be silently wrong — a
5-core that doesn't converge still returns a DataFrame. Silent wrongness is only catchable by
tests, and a function is only cheaply testable if you can call it without a 2 GB file. So the
boundary is drawn to make every dangerous function trivially testable.

| module | LOC | pure | tests |
|---|---|---|---|
| [`protocol.py`](../../../src/gamerec/data_prep/protocol.py) | 419 | yes | 35 |
| [`steam.py`](../../../src/gamerec/data_prep/steam.py) | 587 | no | 15 |
| [`scripts/prep_steam.py`](../../../scripts/prep_steam.py) | 67 | no | — |

---

## 1 · Function lookup

**● = full entry below.** The rest are mechanical — they do what their name says.

| | function | module | does |
|---|---|---|---|
| | `raw_inputs` | steam | resolve the 4 file paths; the only caller of `paths()` |
| | `eligible_users` | steam | users with ≥5 reviews, read from `users.csv` |
| | `sample_users` | steam | seeded, **nested** subsample |
| | `load_interactions` | steam | stream the 2 GB CSV in chunks |
| | `load_games` / `load_metadata` | steam | catalog CSV / JSONL |
| ● | `dedupe_consecutive` | protocol | `A A A B A → A B A` |
| ● | `k_core` | protocol | filter to a **fixpoint** |
| ● | `assign_positions` | protocol | sort + `position` / `rev_position` / `n_user` |
| ● | `densify_ids` | protocol | `app_id → item_id` 0..N-1, no gaps |
| ● | `temporal_cutoff` | protocol | the date that splits train from test |
| ● | `loo_roles` | protocol | `train` / `val` / `test` from `rev_position` |
| | `temporal_roles` | protocol | `train` / `test` from the cutoff |
| ● | `apply_day_zero_holdout` | protocol | **the T1.2 invariant** |
| ● | `sample_day_zero` | protocol | 400 newest, popularity-stratified |
| | `build_items` | steam | assemble `items.parquet` |
| | `write_artifacts` | steam | 4 files, flat, zstd |
| | `prepare` | steam | the 14-step orchestrator |
| | `_final_stats` / `_build_splits` | steam | `stats.json` / `splits.json` |
| | `_check_expectations` | steam | fail if the shape drifted |
| | `user_histories` | protocol | **the read path** — see §4 |
| | `gini` | protocol | inequality of a distribution |

---

## 2 · The build, step by step

`prepare()` in [`steam.py`](../../../src/gamerec/data_prep/steam.py). Fourteen steps, linear.
Three of them are ordered the way they are for a reason, and those are marked **⟨order matters⟩**.

---

### 1–3 · Getting the rows

```
eligible_users()   users.csv 14,306,064 rows  ->  1,910,831 ids  (>= 5 reviews)
sample_users()                                ->    160,000 ids  (seed 42)
load_interactions() recommendations.csv 41.2M ->  1,879,005 rows
```

`eligible_users` reads the **193 MB** file, not the 2 GB one. Its `reviews` column sums to
exactly 41,154,794 — the review file's row count — so it answers eligibility exactly.

`sample_users` uses `rng.permutation(eligible)[:n]`, **not** `rng.choice(size=n)`.

> **Why.** `permutation[:n]` is *nested*: sample(120k) ⊂ sample(160k) ⊂ sample(200k). `choice`
> reshuffles for every `n`, so changing the subsample size would change *which* users you had —
> and every metric shift afterwards gets blamed on the size instead of the swap.
> `test_subsample_is_nested_under_a_growing_n`

`load_interactions` streams 4 M rows at a time with a **boolean mask array**, not `Series.isin`:

```python
mask = np.zeros(int(keep_users.max()) + 1, dtype=bool)
mask[keep_users] = True
...
sub = chunk[uid < mask.shape[0]]  # <- the bounds guard is mandatory
sub = sub[mask[sub["user_id"].to_numpy()]]
```

> **Trap.** Real user ids run *above* the sampled maximum. Without `uid < mask.shape[0]` you get
> an `IndexError` partway through a four-minute run.
> `test_a_user_above_the_sample_maximum_is_not_an_index_error`

---

### 4 · `assign_positions()` ●

`protocol.py` · pure · 3 tests &nbsp;|&nbsp; adds `position`, `rev_position`, `n_user`

```python
out = df.sort_values([user_col, ts_col, tiebreak_col], kind="stable")
out["position"] = grouped.cumcount()
out["rev_position"] = out["n_user"] - out["position"] - 1
```

**`rev_position` counts from the end.** That single column turns leave-one-out from a groupby
into a filter: test is `0`, val is `1`, train is `>= 2`.

> **Trap.** `tiebreak_col` is not optional. Steam review dates have **day resolution**, so a user
> who reviewed three games on one afternoon has no defined order without `review_id` — and the
> "last" interaction, which *is* the LOO target, would change between runs.
> `test_same_day_interactions_are_ordered_by_the_tiebreak_column`

---

### 5 · `dedupe_consecutive()` ●

`protocol.py` · pure · 3 tests &nbsp;|&nbsp; **removed 1 row of 1,879,005**

```python
same_item = df[item_col].to_numpy()[1:] == df[item_col].to_numpy()[:-1]
same_user = df[user_col].to_numpy()[1:] == df[user_col].to_numpy()[:-1]
is_repeat = np.concatenate([[False], same_item & same_user])
```

`A A A B A → A B A`. **The trailing `A` survives** — that is the entire point.

> **Trap 1.** `drop_duplicates(['user','item'])` gives `A B`, silently deleting a genuine
> re-acquisition months later. Only *adjacent* repeats are logging artifacts.
> **Trap 2.** The `same_user` term. A bare `shift()` drops user 2's first row whenever it
> matches user 1's last.
> `test_dedupe_collapses_only_consecutive_repeats` · `test_dedupe_does_not_bridge_two_users`

**Honest note:** on this corpus the rule removed **1 row**. Steam permits one review per user per
game, so `A A` essentially cannot occur. Implemented, tested, and inert here — worth knowing
before you assume it did something.

---

### 6 · `k_core()` ●

`protocol.py` · pure · 4 tests &nbsp;|&nbsp; **1,879,005 → 1,845,111 rows in 4 iterations**

```python
for i in range(1, max_iters + 1):
    n_before = len(out)
    out = out[out[user_col].isin(users_with_enough)]
    out = out[out[item_col].isin(items_with_enough)]
    if len(out) == n_before:
        return out.copy(), i
raise ProtocolError("k-core did not converge ...")
```

**It must loop.** Dropping sparse items pushes users under the threshold; dropping those users
pushes more items under. Measured here: **4 rounds** to a fixpoint.

> **Trap.** A single pass returns a frame that violates the threshold it advertises. Measured on
> this exact corpus: **1,298 users left below 5, and 5,318 rows kept that should have been
> dropped.** Nothing crashes. You get a DataFrame, plausible counts, and a false "5-core" label
> on your results.
> `test_five_core_converges_to_a_simultaneous_fixpoint`

`max_iters` raises rather than hanging, so a degenerate corpus stops the run.
`test_five_core_stops_rather_than_looping_forever`

---

### 7 · `assign_positions()` again ⟨order matters⟩

k-core **deleted rows**, so every `position` / `rev_position` / `n_user` from step 4 is now stale.
Recomputing here is what makes step 11's LOO split correct.

Skip this and `rev_position == 0` no longer means "last interaction" for any user who lost a row.

---

### 8 · `densify_ids()` ●

`protocol.py` · pure · 1 test &nbsp;|&nbsp; `app_id` → `item_id` **0..14,623**

```python
lookup, dense = np.unique(np.asarray(values), return_inverse=True)
```

**This is a contract, not a convenience.** Row *i* of `item_emb.npy` is item *i*. Row *i* of the
SASRec embedding table is item *i*. Position *i* of a full-catalog score vector is item *i*.

> **Trap.** One gap in the id space misaligns all three, and the symptom is *bad metrics*, not an
> error.
> `test_item_ids_are_dense_and_contiguous_from_zero`

---

### 9 · `temporal_cutoff()` ● ⟨order matters⟩

`protocol.py` · pure · 2 tests &nbsp;|&nbsp; q=0.9 → **2022-07-10**

```python
return pd.Timestamp(df[ts_col].quantile(quantile))
```

**Quantile of *interactions*, not of users.** A user with 400 reviews should move the cutoff 400
times as much as a user with one — the split is about *when the data happened*.

**Computed before the day-zero holdout**, so the cutoff is a property of the data and does not
shift depending on which items were carved out.

> `test_temporal_cutoff_is_a_quantile_of_interactions_not_of_users`

---

### 10 · `sample_day_zero()` ●

`protocol.py` · pure · 10 tests &nbsp;|&nbsp; 400 items · bands **6 · 10 · 21 · 76** · 2021-08 → 2023-05

```python
order = np.lexsort((ids, -rank(recency)))[:pool]  # newest `pool`, ties by item_id
ranked = pd.Series(pop).rank(method="first")  # rank BEFORE qcut
band_of = pd.qcut(ranked, bands, labels=False)
chosen = rng.choice(np.sort(ids[band_of == b]), size=per_band, replace=False)
```

Three non-obvious choices:

| choice | why |
|---|---|
| **oversample to `pool=2000`** | with exactly 400 there is nothing to stratify — the answer would just be "the 400 newest" |
| **stratify by popularity** | new games are systematically less popular; unstratified, this measures *"can it recommend obscure things"* and reports it as *"can it recommend new things"* |
| **require text** | 161 of the 2,000 newest have neither description nor tags. The mechanism is `text → encoder → RQ-VAE → address`; no text means nothing to encode, and the item scores at the floor for a reason unrelated to the claim |

`rank()` before `qcut` because raw interaction counts are heavily tied at the low end and `qcut`
cannot cut on duplicated edges.

> **Guard added after a real scare.** If `pool` covers the whole eligible catalog, "newest"
> silently becomes "any" — a different claim wearing the same name. It now warns.
> `test_a_pool_covering_the_whole_catalog_warns`

---

### 11 · `loo_roles()` ● and `temporal_roles()`

`protocol.py` · pure · 5 tests

```python
np.select([rev == 0, rev == 1], [TEST, VAL], default=TRAIN)  # loo
np.where(df[ts_col] <= cutoff, TRAIN, TEST)  # temporal
```

A filter, not a groupby — because step 7 already computed `rev_position`.

> **Why both splits exist.** LOO is what published SASRec and TIGER numbers use, so it buys
> comparability. But it **leaks**: it splits per user and ignores time globally, so user A's 2015
> test game is predicted by a model trained on user B's 2017 data. Real deployments never have
> tomorrow's data. The temporal split does not leak and is the honest one. Where they disagree,
> that is a finding.
> `test_leave_one_out_train_never_contains_the_test_target`

No validation role on the temporal split — carving one would either leak (taken from after the
cutoff) or shrink training for no benefit.

---

### 12 · `apply_day_zero_holdout()` ● ⟨order matters⟩

`protocol.py` · pure · 3 tests &nbsp;|&nbsp; **the whole T1.2 claim lives here**

```python
mask = np.asarray(is_day_zero, dtype=bool) & (roles.to_numpy() == train_label)
return roles.mask(pd.Series(mask, index=roles.index), excluded_label)
```

One line of logic, in its own function, because it is the entire invariant.

```
before:  train   train   train   val    test
           ^day-zero                     ^day-zero

after:   train  HOLDOUT  train   val    test     <- test SURVIVES
                                                    no row deleted
```

> **The trap, and it is the sharpest one in the stage.** The obvious implementation is "drop every
> row whose item is day-zero". That gives an item with zero training interactions **and zero
> evaluation interactions** — so day-zero recall is computed over an empty set and returns a
> confident **0.0**. It reads as *"the method failed"* when the truth is *"the experiment never
> ran"*. A disappointing number is far harder to notice than a crash.
> `test_day_zero_evaluation_interactions_are_retained_not_deleted`

**Applied identically to both splits.** Temporal does most of the work for free — day-zero items
are recent — but not all of it, since the 2,000-item pool reaches back to 2021-08, before the
2022-07 cutoff.

**k-core is deliberately not re-run afterwards.** It would cascade and could evict the day-zero
items themselves, destroying what was being held out. The 5-core is a property of the *observed*
corpus; the holdout is an evaluation device on top of it.

---

### 13 · The assert

```python
for split in ("loo", "temporal"):
    leaked = int(((df[f"role_{split}"] == TRAIN) & df["is_day_zero"]).sum())
    if leaked:
        raise CorpusError(f"{leaked} day-zero training rows survived ...")
```

Not a log line. A day-zero item with training interactions makes the claim meaningless and
**nothing downstream would notice**.

---

### 14 · Assemble and write

`build_items` → `_final_stats` → `_build_splits` → `_check_expectations` → `write_artifacts`.

`write_artifacts` writes **four flat files**, never `partition_cols`:

> **Why flat is forced, not preferred.** `Manifest.write()` hashes only top-level files, while
> `hub.push_artifact` uploads recursively and `hub.pull_artifact` uses a single-level glob. A
> subdirectory would ship **unhashed** — escaping the provenance stamp — and would not come back
> down on a pull.

---

## 3 · The three guards

Where the code stops rather than continuing with something wrong.

| guard | fires when | why it raises |
|---|---|---|
| `k_core` `max_iters` | no fixpoint in 50 rounds | a degenerate corpus should stop the run, not hang it |
| the day-zero assert | any day-zero training row | the claim is unmeasurable and nothing downstream checks |
| `_check_expectations` | counts drift > 2% | the corpus or the filter changed; everything downstream inherits it |

`_check_expectations` is **skipped on `--dry-run`** — a capped run has a deliberately different
shape, so the guard would always fire.

Its numbers are bootstrapped: run once with `expect_*: null`, read the real values from
`stats.json`, write them in, re-run. The config hash changes, and that is correct.

---

## 4 · Outside the pipeline

`prepare()` never calls these. They exist for whoever reads the artifact.

**`user_histories()`** — the read path. This is how SASRec, the SID-LLM sliding-window builder
and co-visitation all consume `sequences.parquet`:

```python
user_histories(seq, role_col="role_loo", roles=("train",), max_len=50)
# -> {3128: [1107, 743, 1793, ...], ...}
```

The artifact stores one row per interaction, not one row per user holding a list — same content,
but it keeps the columnar compression and avoids 158k object-dtype cells in pandas. This function
is the named way back to the list form, so *"give me the user's history"* is one call rather than
a groupby whose shape you have to remember.

`max_len` keeps the **tail**, since a sequential model wants the signal nearest the prediction.

**`gini()`** — inequality of a distribution, 0 even, 1 all-on-one. Used on item popularity here
(**0.822**) and later on each model's recommendation frequency. A model whose Gini exceeds the
corpus Gini has *amplified* popularity bias rather than inherited it.

---

## 5 · What breaks if you change X

The question you will actually ask in three weeks.

| change this | forces a re-run of |
|---|---|
| `protocol.min_user_interactions` / `min_item_interactions` | **everything**, from step 1 — the catalog changes, so every `item_id` changes |
| `protocol.user_subsample` | **everything**, from step 2 |
| `protocol.dedupe_consecutive` | steps 5–14 |
| `protocol.temporal_cutoff_quantile` | steps 9, 11–14 — histories unchanged, roles change |
| `protocol.day_zero_*` | steps 10–14 only — **histories and item ids unchanged** |
| `protocol.max_seq_len` | nothing in stage 01 — it is a *non-destructive* predicate applied at read time |
| `embed.top_tags` | `items.parquet` only — `sequences.parquet` is untouched |
| `data.expect_*` | nothing; it is a guard, not an input |

**The load-bearing row is the first one.** Changing a core threshold changes which items survive,
which changes `densify_ids`' output, which means every `item_id` in every downstream artifact now
points at a different game. Embeddings, semantic IDs, the SASRec table and the trie are all
invalidated silently — the files still load, the numbers are just wrong.

That is what `manifest.json`'s input hashes exist to catch.

---

## 6 · What surprised us

1. **`recommendations.csv` is sorted by `review_id`** — verified across all 41.15 M rows. Any
   design assuming user or app locality is wrong.
2. **Consecutive dedupe removed 1 row.** Inert on this corpus; see step 5.
3. **`users.csv` exactly reproduces the per-user counts**, removing an entire 2 GB pass.
4. **1,975 items have reviews predating `date_release`** — Early Access. Recorded, not fixed: a
   genuinely new game has a release date, not a first-interaction date.
5. **The dry run's day-zero window spanned 1997–2023**, which looked like a broken recency filter.
   It was not — at 5,000 users the catalog is 1,978 items and the pool is 2,000, so "the newest
   2,000" was everything. Now warned about explicitly.
