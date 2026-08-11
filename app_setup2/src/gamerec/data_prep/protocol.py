"""The preprocessing rules, as pure functions.

Every function here takes a DataFrame (or plain arrays) and returns a new one.
Nothing reads a file, resolves a path, or knows what "Steam" is — that lives in
`steam.py`. The separation is not tidiness: these are the functions that encode
a rule we would otherwise get wrong *silently*, so they are the ones worth
unit-testing, and they are only testable in isolation if they are pure.

The silent failures being guarded against, specifically:

- a 5-core filter that runs once instead of to a fixpoint, leaving users below
  the threshold it claims to enforce;
- a dedupe that collapses *all* repeats rather than consecutive ones, deleting
  genuine re-acquisitions;
- a leave-one-out split that leaks the target into training;
- a day-zero holdout that deletes the evaluation interactions it was supposed
  to measure against.

None of those crash. All of them produce a number that looks fine.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

TRAIN = "train"
VAL = "val"
TEST = "test"
HOLDOUT_EXCLUDED = "holdout_excluded"


class ProtocolError(ValueError):
    """A preprocessing rule was asked for something it cannot deliver."""


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def dedupe_consecutive(
    df: pd.DataFrame,
    *,
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> pd.DataFrame:
    """Collapse runs of the same item within a user: ``A A A B A -> A B A``.

    Assumes `df` is already sorted by user then time.

    Note the trailing `A` survives. That is the whole point of the rule and the
    reason `drop_duplicates([user, item])` is the wrong tool — it would give
    ``A B``, silently deleting a genuine re-acquisition months later. Only
    *adjacent* repeats are logging artifacts.

    The user-boundary guard matters too: a bare `shift()` would drop user 2's
    first interaction whenever it happens to match user 1's last.
    """
    if df.empty:
        return df.copy()

    same_item = df[item_col].to_numpy()[1:] == df[item_col].to_numpy()[:-1]
    same_user = df[user_col].to_numpy()[1:] == df[user_col].to_numpy()[:-1]
    is_repeat = np.concatenate([[False], same_item & same_user])
    return df.loc[~is_repeat].copy()


def k_core(
    df: pd.DataFrame,
    *,
    user_col: str = "user_id",
    item_col: str = "item_id",
    min_user: int = 5,
    min_item: int = 5,
    max_iters: int = 50,
) -> tuple[pd.DataFrame, int]:
    """Drop sparse users and items until *both* thresholds hold simultaneously.

    Returns the filtered frame and the number of iterations it took.

    **This must iterate.** Dropping an item pushes some users below `min_user`;
    dropping those users pushes more items below `min_item`. A single pass
    leaves a frame that violates the very thresholds it advertises — measured
    on the real corpus, one pass leaves 1,298 users under 5 and keeps 5,318
    rows it should have dropped. Convergence took 4 rounds.

    Raises `ProtocolError` rather than looping forever if it does not converge.
    """
    if min_user < 1 or min_item < 1:
        raise ProtocolError(f"thresholds must be >= 1, got min_user={min_user} min_item={min_item}")

    out = df
    for i in range(1, max_iters + 1):
        n_before = len(out)

        user_counts = out[user_col].value_counts()
        keep_users = user_counts.index[user_counts >= min_user]
        out = out[out[user_col].isin(keep_users)]

        item_counts = out[item_col].value_counts()
        keep_items = item_counts.index[item_counts >= min_item]
        out = out[out[item_col].isin(keep_items)]

        if len(out) == n_before:
            return out.copy(), i

    raise ProtocolError(
        f"k-core did not converge in {max_iters} iterations "
        f"(min_user={min_user}, min_item={min_item}). "
        "Either the thresholds are too aggressive for this corpus or the data is degenerate."
    )


# ---------------------------------------------------------------------------
# Sequence positions
# ---------------------------------------------------------------------------


def assign_positions(
    df: pd.DataFrame,
    *,
    user_col: str = "user_id",
    ts_col: str = "ts",
    tiebreak_col: str = "review_id",
) -> pd.DataFrame:
    """Sort into per-user chronological order and number each interaction.

    Adds three columns:

    - `position`     — 0-based, chronological, within the user
    - `rev_position` — counted from the end; 0 is the user's last interaction
    - `n_user`       — the user's sequence length, denormalized

    `rev_position` is what turns leave-one-out from a groupby into a filter:
    test is `rev_position == 0`, validation is `1`, training is `>= 2`.

    **`tiebreak_col` is not optional.** Steam review dates have day resolution,
    so a user who reviewed three games on one afternoon has no defined order
    without it, and the "last" interaction — the LOO target — would vary
    between runs.

    Must be re-run after any filtering, since dropping rows makes every
    position stale.
    """
    out = df.sort_values([user_col, ts_col, tiebreak_col], kind="stable").reset_index(drop=True)

    grouped = out.groupby(user_col, sort=False)
    n_user = grouped[ts_col].transform("size")
    position = grouped.cumcount()

    out["position"] = position.astype("int32")
    out["n_user"] = n_user.astype("int32")
    out["rev_position"] = (out["n_user"] - out["position"] - 1).astype("int32")
    return out


def densify_ids(values: Sequence[Any] | np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary ids onto a dense contiguous range ``0..N-1``.

    Returns `(dense_ids, lookup)` where `lookup[dense_id]` is the original
    value, sorted ascending.

    Everything downstream indexes by row: `item_emb.npy` row *i* is item *i*,
    the SASRec embedding table row *i* is item *i*, and the full-catalog score
    vector position *i* is item *i*. A gap in the id space silently misaligns
    all three, and the symptom is bad metrics rather than an error.
    """
    lookup, dense = np.unique(np.asarray(values), return_inverse=True)
    return dense.astype("int32"), lookup


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def temporal_cutoff(
    df: pd.DataFrame,
    *,
    ts_col: str = "ts",
    quantile: float = 0.9,
) -> pd.Timestamp:
    """The timestamp splitting train from test in the global temporal split.

    The quantile is taken over **interactions**, not users. A user with 400
    reviews should move the cutoff 400 times as much as a user with one — the
    split is about when the data happened, not about who produced it.
    """
    if not 0.0 < quantile < 1.0:
        raise ProtocolError(f"quantile must be strictly between 0 and 1, got {quantile}")
    return pd.Timestamp(df[ts_col].quantile(quantile))


def loo_roles(df: pd.DataFrame, *, rev_position_col: str = "rev_position") -> pd.Series:
    """Leave-one-out roles: last interaction is test, second-to-last is val.

    Requires `assign_positions` to have run. Users with fewer than 3
    interactions cannot supply all three roles, but the 5-core guarantees at
    least 5, so this is not a case that arises after filtering.
    """
    rev = df[rev_position_col]
    return pd.Series(
        np.select([rev == 0, rev == 1], [TEST, VAL], default=TRAIN),
        index=df.index,
        dtype="object",
    )


def temporal_roles(
    df: pd.DataFrame,
    *,
    ts_col: str = "ts",
    cutoff: pd.Timestamp,
) -> pd.Series:
    """Global temporal roles: everything at or before `cutoff` trains.

    No validation role. The temporal split's purpose is an honest measurement,
    and carving a validation slice out of it would either leak (if taken from
    after the cutoff) or shrink training for no benefit.
    """
    return pd.Series(
        np.where(df[ts_col] <= cutoff, TRAIN, TEST),
        index=df.index,
        dtype="object",
    )


def apply_day_zero_holdout(
    roles: pd.Series,
    is_day_zero: pd.Series | np.ndarray,
    *,
    train_label: str = TRAIN,
    excluded_label: str = HOLDOUT_EXCLUDED,
) -> pd.Series:
    """Remove day-zero items from training **without deleting their eval rows**.

    Rewrites `train -> holdout_excluded` only where the item is held out.
    Rows already labelled `val` or `test` are left exactly as they are.

    This one-line body is a function on its own because it is the entire T1.2
    invariant. The tempting shortcut — dropping every row whose item is
    day-zero — gives an item with zero training interactions *and* zero
    evaluation interactions, so day-zero recall is measured over an empty set
    and comes back as a confident 0.0 or a NaN. The claim would be untestable
    and would look merely disappointing rather than broken.
    """
    mask = np.asarray(is_day_zero, dtype=bool) & (roles.to_numpy() == train_label)
    return roles.mask(pd.Series(mask, index=roles.index), excluded_label)


# ---------------------------------------------------------------------------
# Day-zero item selection
# ---------------------------------------------------------------------------


def sample_day_zero(
    item_id: np.ndarray,
    recency_key: np.ndarray,
    popularity: np.ndarray,
    eligible: np.ndarray,
    *,
    n_items: int = 400,
    pool: int = 2000,
    bands: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the day-zero holdout: newest releases, stratified by popularity.

    Returns `(item_ids, band)` — both sorted by item_id, `band` in `0..bands-1`
    with 0 the least popular.

    Three things this gets right that the obvious version does not:

    **Eligibility.** Items with neither a description nor tags are excluded.
    The entire day-zero mechanism is description -> frozen encoder -> frozen
    RQ-VAE -> address; an item with no text has nothing to encode and would
    score at the floor for a reason that has nothing to do with the claim.
    Measured: 161 of the 2,000 newest items are in this state.

    **Oversampling before stratifying.** Taking exactly `n_items` newest leaves
    nothing to stratify — the answer would just be "the 400 newest". A 5x pool
    gives the bands room to be genuinely different.

    **Stratifying at all.** New games are systematically less popular than old
    ones, so an unstratified newest-N holdout measures "can the model recommend
    obscure things" and reports it as "can the model recommend new things".
    Bands separate the two, and stage 06 reports recall per band.
    """
    if n_items % bands:
        raise ProtocolError(f"n_items={n_items} is not divisible by bands={bands}")
    if pool < n_items:
        raise ProtocolError(f"pool={pool} is smaller than n_items={n_items}; nothing to stratify")

    item_id = np.asarray(item_id)
    keep = np.asarray(eligible, dtype=bool)
    if keep.sum() < n_items:
        raise ProtocolError(
            f"only {int(keep.sum())} eligible items but {n_items} requested. "
            "Most likely day_zero_require_text is removing too much."
        )

    ids = item_id[keep]
    rec = np.asarray(recency_key)[keep]
    pop = np.asarray(popularity)[keep]

    # Newest `pool` items; ties broken by ascending item_id so the pool is
    # reproducible when many games share a release date. Items with no release
    # date rank last and so never enter the pool, which is correct — an item
    # with an unknown release date is not evidence of recency.
    order = np.lexsort((ids, -pd.Series(rec).rank(method="dense").to_numpy()))[:pool]
    ids, pop = ids[order], pop[order]

    # If the pool did not bite, "newest" silently became "any" and the holdout
    # is measuring unfamiliarity rather than recency. That is a different claim
    # wearing the same name, so it must not pass unremarked.
    if pool >= len(keep[keep]):
        warnings.warn(
            f"day-zero pool={pool} covers the entire eligible catalog "
            f"({int(keep.sum())} items), so the recency filter did nothing: the "
            "holdout is a popularity-stratified random sample, not the newest "
            "releases. Lower day_zero_recency_pool to restore it.",
            stacklevel=2,
        )

    # Rank before qcut: raw interaction counts are heavily tied at the low end
    # and qcut cannot cut on duplicated edges.
    ranked = pd.Series(pop).rank(method="first")
    band_of = pd.qcut(ranked, bands, labels=False).to_numpy()

    per_band = n_items // bands
    rng = np.random.default_rng(seed)
    picked_ids: list[np.ndarray] = []
    picked_band: list[np.ndarray] = []
    for b in range(bands):
        in_band = np.sort(ids[band_of == b])
        if len(in_band) < per_band:
            raise ProtocolError(
                f"band {b} has {len(in_band)} items but {per_band} are needed. "
                f"Raise day_zero_recency_pool above {pool}."
            )
        chosen = rng.choice(in_band, size=per_band, replace=False)
        picked_ids.append(chosen)
        picked_band.append(np.full(per_band, b, dtype="int8"))

    out_ids = np.concatenate(picked_ids)
    out_band = np.concatenate(picked_band)
    order = np.argsort(out_ids)
    return out_ids[order], out_band[order]


# ---------------------------------------------------------------------------
# Reading a history back out
# ---------------------------------------------------------------------------


def user_histories(
    df: pd.DataFrame,
    *,
    user_col: str = "user_id",
    item_col: str = "item_id",
    role_col: str | None = None,
    roles: Sequence[str] = (TRAIN,),
    max_len: int | None = None,
) -> dict[int, list[int]]:
    """Per-user game history, in chronological order.

    ``{user_id: [item_id, ...]}``. This is what SASRec, the SID-LLM
    sliding-window builder and co-visitation all consume.

    `sequences.parquet` stores one row per interaction rather than one row per
    user holding a list — same content, but it keeps the columnar compression
    and avoids 158k object-dtype cells in pandas. This function is the named
    way back to the list form, so "give me the user's history" is one call
    rather than a groupby you have to remember the shape of.

    `max_len` keeps the *most recent* `max_len` items, which is what a
    sequential model wants — truncating from the front would throw away the
    signal nearest the prediction.

    Assumes `df` is sorted by `(user_col, position)`, which is how the artifact
    is written.
    """
    out = df
    if role_col is not None:
        out = out[out[role_col].isin(list(roles))]

    grouped = out.groupby(user_col, sort=False)[item_col]
    histories = {int(u): [int(i) for i in items] for u, items in grouped}
    if max_len is not None:
        histories = {u: items[-max_len:] for u, items in histories.items()}
    return histories


# ---------------------------------------------------------------------------
# Beyond-accuracy summary statistics
# ---------------------------------------------------------------------------


def gini(counts: np.ndarray | pd.Series | Sequence[float]) -> float:
    """Inequality of a distribution: 0 is perfectly even, 1 is all on one item.

    Reported for the item popularity distribution at prep time so there is a
    baseline to compare each model's recommendation Gini against. A model whose
    output is more unequal than the data it learned from has amplified
    popularity bias rather than merely inherited it.
    """
    x = np.sort(np.asarray(counts, dtype="float64"))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * (index * x).sum()) / (n * x.sum()) - (n + 1.0) / n)
