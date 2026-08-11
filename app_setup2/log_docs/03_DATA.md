# 03 · The data

*What we were given, what we turn it into, and which file does the turning.*

**Status:** built and measured. Every number below came out of a real run.
**Last updated:** 2026-08-11

---

## 1 · What we were given

The [Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)
dump from Kaggle. Four files, 2.1 GB.

| file | size | what it holds | what we take |
|---|---|---|---|
| `recommendations.csv` | 2.0 GB | **41,154,794 reviews.** One row = one user, one game, one date, thumbs up/down, hours played | the interactions — this is the whole behavioural signal |
| `games.csv` | 4.9 MB | 50,872 games: title, release date, price, platforms, Steam's rating label | catalog metadata |
| `games_metadata.json` | 17.5 MB | description text + community tags per game | the text the semantic IDs are computed from |
| `users.csv` | 193 MB | 14,306,064 users: how many products owned, how many reviews written | **the eligibility pass** — see below |

**We were given 41.2 million Steam reviews. Each review is one user, one game, one
date.** That is all the signal there is. There is no purchase log and no playtime log in
this dump, so **the ordered list of games a user reviewed is our proxy for the order they
acquired them.**

That proxy is worth stating plainly, because it is a limit on every claim downstream:

> **This is a review history, not a play history.** A user reviews a small fraction of what
> they own. So "user 51580's sequence" means *the games they wrote reviews for, in the
> order they wrote them* — not everything they played. It is the standard treatment for
> this corpus, and it is recorded in `00_SCOPE.md` §3 alongside the other non-claims.

Two things the raw data does **not** contain that the project docs originally assumed:

- **No `genres` column.** This corpus has **441 free-text community tags** (median 11 per
  game), not the 22 curated genres the earlier plan cited. We keep the tags and use the
  corpus-wide top 25 as a genre proxy (`primary_tags`). Recorded in `DECISIONS.md`.
- **Day-resolution dates.** A user who reviewed three games on one afternoon has no
  defined order without a tiebreaker, so we sort by `review_id` as well. Without it the
  leave-one-out target would change between runs.

### The one measurement that saved a pass

`users.csv` looked like an aggregate file we could ignore. It is not: its `reviews` column
sums to **exactly 41,154,794** — the row count of `recommendations.csv` — and `reviews >= 5`
yields **exactly 1,910,831** users, the same answer as a full scan of the 2 GB file.

So "which users have enough history to learn from" costs a 193 MB read instead of a 2 GB one.

---

## 2 · How it becomes the four artifacts

```
users.csv            -> who has enough history to learn from
                          1,910,831 users with >= 5 reviews
                            |
                            |  keep 160,000 of them (seeded, nested)
                            v
recommendations.csv  -> their reviews, sorted by user then date then review_id
                          1,879,005 interactions
                            |
                            |  drop consecutive repeats            (removed 1 row)
                            |  5-core until nothing more falls out (4 rounds, -33,894)
                            v
                     sequences.parquet    THE PER-USER HISTORY
                          158,685 users · 14,624 games · 1,845,111 interactions
                            |
                            +-- last game per user        -> test         \
                            +-- second-to-last            -> validation    |  splits.json
                            +-- everything before         -> train         |  records the
                            +-- global cutoff 2022-07-10  -> temporal split|  rules + counts
                            +-- 400 newest games          -> day-zero:    /
                                    excluded from training,
                                    KEPT for evaluation

games.csv + games_metadata.json
                     -> items.parquet     THE CATALOG
                          14,624 games · dense item_id · title · tags · description

                     -> stats.json        every count produced along the way
```

### `sequences.parquet` — the per-user history

**This is the file SASRec and the SID-LLM train on.** One row per interaction, sorted by
`(user_id, position)`, so a user's history is a contiguous block:

```
user_id  item_id  ts          position  rev_position  role_loo
   3128     1107  2020-02-17         0            15  train      <-- this user's
   3128      743  2020-07-17         1            14  train          history,
   3128     1793  2020-09-15         2            13  train          in order
    ...       ...        ...       ...           ...  ...
   3128     4021  2022-03-08        14             1  val
   3128     9930  2022-06-19        15             0  test
```

`rev_position` counts from the end, which turns leave-one-out from a groupby into a filter:
test is `rev_position == 0`, validation is `1`, training is `>= 2`.

**Why one row per interaction rather than one row per user holding a list.** Same content,
different physical layout. Co-visitation needs item *pairs* per user, which is a self-join
and needs long format anyway; the popularity floor is one `value_counts()`; evaluation
needs `(user, target)` filters. A list column in pandas would be 158k object-dtype cells
each wrapping a small array — slower to load, several times the memory, and it loses the
columnar compression that keeps this file at 12 MB.

To get the list form back, call `protocol.user_histories(...)`:

```python
user_histories(seq, role_col="role_loo", roles=("train",), max_len=50)
# -> {3128: [1107, 743, 1793, ...], ...}
```

That is a named function precisely so "give me the user's history" is one call rather than
a groupby you have to remember the shape of.

### `items.parquet` — the catalog

One row per game, **ordered by a dense `item_id` running 0..14,623**. That ordering is a
contract: row *i* of `item_emb.npy` is item *i*, row *i* of the SASRec embedding table is
item *i*, and position *i* of a full-catalog score vector is item *i*. A gap would silently
misalign all three, so `densify_ids` is tested for contiguity.

Carries `title`, `date_release`, `tags`, `primary_tags`, `description`, `has_text`,
`n_interactions`, `n_train_loo`, `n_train_temporal`, `is_day_zero`, `day_zero_band`, and
the platform/price/rating columns the UI wants.

`n_train_loo` and `n_train_temporal` exist so the day-zero invariant can be audited from
this file alone: for every day-zero item, both are 0.

### `splits.json` — the rules, not the rows

Per-row membership lives in the two role columns of `sequences.parquet`. This file records
the **rules, the constants and the counts**, and names the columns so nothing downstream
hardcodes them. It also carries the 400 day-zero item ids and this line:

```
"eval_selector": "sequences.parquet: is_day_zero & role_<split> in {val, test}"
```

Inlining the ~400k `(user, item)` evaluation pairs here would produce a 15 MB JSON that is
neither diffable nor greppable — which is the stated reason the format table chose JSON.

### `stats.json` — the audit trail

Flat, dotted keys, so comparing two runs is a glob and a `pd.json_normalize` rather than a
bespoke parser. Every count the pipeline produced, including the ones that came out boring.

---

## 3 · Which file does what

Three new code files. That is the whole stage.

| file | what it does |
|---|---|
| [`data_prep/protocol.py`](../src/gamerec/data_prep/protocol.py) | **The rules**, as pure functions on DataFrames: 5-core, dedupe, positions, both splits, day-zero sampling, `user_histories`, Gini. Knows nothing about Steam and touches no files — which is exactly why it is the part that gets unit-tested. |
| [`data_prep/steam.py`](../src/gamerec/data_prep/steam.py) | **The Steam-specific reading and writing.** Finds the four files, streams the 2 GB one in chunks, joins the metadata, calls `protocol.py` in the right order, writes the four artifacts. |
| [`scripts/prep_steam.py`](../scripts/prep_steam.py) | **The entrypoint.** Parses `--config`, stamps the manifest, calls `steam.prepare()`, optionally pushes to HF. Short enough to read in one screen. |
| [`configs/steam.yaml`](../configs/steam.yaml) | Every knob, in one file. Nothing is hardcoded in the two modules above. |
| [`core/env.py`](../src/gamerec/core/env.py) | Where data and artifacts live on this machine. The only place a path is resolved. |
| [`core/manifest.py`](../src/gamerec/core/manifest.py) | The provenance stamp: git SHA, config hash, seed, machine, and **the hashes of the four raw files consumed**. |

Run it:

```bash
python scripts/prep_steam.py --config configs/steam.yaml            # ~3 min cold, 21 s warm
python scripts/prep_steam.py --config configs/steam.yaml --dry-run 5000   # the whole path, small
```

---

## 4 · The questions this stage gets asked

**Why 5-core, and why must it iterate?** Below five interactions there is nothing to learn
from a user and nothing to learn about an item — the model would just memorise noise. It
has to iterate because the two filters interact: dropping sparse items pushes some users
below five, which pushes more items below five. Measured here: **4 rounds** to reach a
fixpoint. A single pass leaves users that violate the threshold the filter claims to
enforce, and nothing crashes to tell you.

**Why subsample 160,000 users?** Full 5-core over the corpus leaves ~1.9 M sequences — 12×
what a 12-hour Kaggle SFT session can absorb with sliding windows. 160k lands at 158,685
sequences and 14,624 items, which is the scale the published Steam benchmarks sit at. The
sample is drawn with `permutation(...)[:n]` rather than `choice(size=n)`, so growing `n`
*adds* users instead of reshuffling them — otherwise changing the size would change which
users you had, and every metric shift would get blamed on the wrong cause.

**Why both splits?** Leave-one-out is what published SASRec and TIGER numbers use, so it
buys comparability. But it leaks: user A's test game may be from 2015 while user B's
training games are from 2017, so the model learns from the future to predict the past. The
temporal split (global cutoff at **2022-07-10**) does not leak and is the honest one.
Disagreement between them is a finding, not an error.

**Why are day-zero items excluded from training but kept for evaluation?** The claim is
"a game with zero training interactions is still recommendable". Testing it needs items the
model never trained on **and** real interactions to score against. The tempting shortcut —
dropping every row whose item is day-zero — gives an item with zero training interactions
*and* zero evaluation interactions, so recall is computed over an empty set and returns a
confident 0.0. The claim would look merely disappointing instead of untestable. So the
rows stay, relabelled `holdout_excluded` in the training region only.

**Why are the day-zero items the newest games rather than a random 400?** Because "day-zero"
means new, not obscure. But new games are also systematically less popular, so an
unstratified newest-400 would measure "can it recommend obscure things" and report it as
"can it recommend new things". The 400 are drawn from the 2,000 newest, **stratified across
four popularity bands** — measured medians **6 · 10 · 21 · 76** interactions, release window
**2021-08-18 → 2023-05-26**. Stage 06 reports recall per band.

**Why store the history long instead of as lists?** Answered in §2 above: the consumers
want filters and joins, not lists, and `user_histories()` gives the list form back in one
call.

---

## 5 · What the run actually produced

| | |
|---|---|
| eligible users (≥5 reviews) | 1,910,831 |
| sampled | 160,000 → 1,879,005 interactions |
| consecutive repeats removed | **1** |
| k-core rounds | **4** (−33,894 rows) |
| **sequences** | **158,685** |
| **items** | **14,624** |
| **interactions** | **1,845,111** |
| sequence length mean / median / p95 / max | 11.63 / 8 / 30 / 1,131 |
| item popularity Gini | 0.822 |
| date range | 2010-10-15 → 2022-12-31 |
| temporal cutoff (q=0.9) | 2022-07-10 · 47% of users have a test row |
| day-zero items | 400 · **0 training rows in both splits** |
| day-zero eval rows | 7,854 (LOO) · 6,317 (temporal) |
| items with no text at all | 572 (3.9%) |
| unique community tags | 441 |
| artifact size | 14 MB |

**Consecutive dedupe removed 1 row out of 1.9 million.** Steam permits one review per user
per game, so `A A` essentially cannot occur. The rule is implemented and tested because it
is in the protocol and because the next corpus may need it — but on this data it is inert,
and that is worth knowing before someone assumes it did something.

**1,975 items have reviews predating their `date_release`** — Early Access, where players
review a game months before it formally launches. Recorded rather than fixed:
`date_release` is still the right recency key, because a genuinely new game has a release
date, not a first-interaction date.
