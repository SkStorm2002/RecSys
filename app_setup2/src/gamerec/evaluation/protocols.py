"""Turning the stage-01 artifact into an evaluation task.

An `EvalTask` is the complete statement of "what we are asking a model to do":
the users, the history each one is scored from, the items that count as
correct, and the items to hide because the user already has them.

Building it here — once, from the artifact — rather than inside each model is
what stops two lanes from being evaluated against subtly different ground
truth. A comparison between models scored on different tasks is not a
comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from gamerec.evaluation.metrics import PAD

if TYPE_CHECKING:
    from collections.abc import Sequence

TRAIN = "train"
VAL = "val"
TEST = "test"


class EvalError(ValueError):
    """The evaluation task cannot be built as asked."""


@dataclass(frozen=True, slots=True)
class EvalTask:
    """One split's evaluation, fully specified.

    `histories[i]` is user `user_ids[i]`'s training items in chronological
    order — the only input a model may see. `target_users` indexes into
    `user_ids`, so targets stay flat and vectorisable while histories stay
    per-user and iterable.
    """

    split: str
    user_ids: np.ndarray
    histories: list[np.ndarray]
    target_users: np.ndarray
    target_items: np.ndarray
    n_items: int
    item_popularity: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_targets(self) -> int:
        return len(self.target_items)

    def mask_seen(self, scores: np.ndarray, row: int) -> None:
        """Hide the user's training items by setting their scores to -inf.

        Recommending a game someone already owns is not a recommendation, and
        leaving them in lets a model bank most of its top-K on items it has
        already seen the user take.

        **Safe here specifically**: measured on this corpus, zero targets in
        either split also appear in that user's training history — Steam allows
        one review per user per game, so an item cannot recur in a sequence.
        On a corpus where items *can* repeat this would hide real answers and
        would need re-thinking rather than re-using.
        """
        scores[self.histories[row]] = -np.inf


def load_task(
    prep_dir: str | Path,
    split: str,
    *,
    max_seq_len: int | None = None,
    include_val_in_history: bool = True,
) -> EvalTask:
    """Build the evaluation task for one split from `01_prep/`.

    `include_val_in_history` applies to leave-one-out only, where validation is
    a real position in the sequence. At test time the model is allowed to have
    seen it — withholding it would score the model on a history that never
    exists in deployment.

    Day-zero rows carry the role `holdout_excluded` and so are absent from
    every history by construction. They still appear as targets, which is the
    whole point of the holdout.
    """
    prep = Path(prep_dir)
    seq = pd.read_parquet(prep / "sequences.parquet")
    items = pd.read_parquet(prep / "items.parquet")

    role_col = f"role_{split}"
    if role_col not in seq.columns:
        raise EvalError(f"{prep / 'sequences.parquet'} has no column {role_col!r}")

    history_roles = [TRAIN, VAL] if (include_val_in_history and split == "loo") else [TRAIN]
    history = seq[seq[role_col].isin(history_roles)]
    targets = seq[seq[role_col] == TEST]
    if targets.empty:
        raise EvalError(f"split {split!r} has no test rows")

    # Only users who have something to predict. A user with test rows but no
    # training history is kept — that is a legitimate cold-ish case, and
    # dropping it silently would flatter every model.
    user_ids = np.sort(targets["user_id"].unique())
    row_of_user = pd.Series(np.arange(len(user_ids)), index=user_ids)

    history = history.sort_values(["user_id", "position"], kind="stable")
    grouped = dict(iter(history.groupby("user_id", sort=False)["item_id"]))

    # Truncate within the history, not by `rev_position`. `rev_position` counts
    # from the end of the *full* sequence, which includes the test rows — so
    # filtering on it drops the last max_seq_len-1 items on leave-one-out, and
    # a per-user-varying number on the temporal split, where the history ends
    # wherever the cutoff happens to fall. Keeping the tail is also what a
    # sequential model wants: the signal nearest the prediction.
    histories = []
    for user in user_ids:
        seen = (
            grouped[user].to_numpy(dtype=np.int64)
            if user in grouped
            else np.empty(0, dtype=np.int64)
        )
        histories.append(seen[-max_seq_len:] if max_seq_len is not None else seen)

    return EvalTask(
        split=split,
        user_ids=user_ids,
        histories=histories,
        target_users=row_of_user.loc[targets["user_id"]].to_numpy(),
        target_items=targets["item_id"].to_numpy(dtype=np.int64),
        n_items=len(items),
        item_popularity=items["n_interactions"].to_numpy(),
    )


def day_zero_items(prep_dir: str | Path) -> np.ndarray:
    """The held-out item ids, for slicing any result down to the T1.2 claim."""
    splits = json.loads((Path(prep_dir) / "splits.json").read_text())
    return np.asarray(splits["day_zero"]["item_ids"], dtype=np.int64)


def restrict_to_items(task: EvalTask, keep: Sequence[int] | np.ndarray) -> EvalTask:
    """The same task, with targets narrowed to `keep`.

    This is how the day-zero claim gets measured: identical users, identical
    histories, identical model output — only the set of answers that count
    changes. Users left with no target are dropped, and the count of them is
    what `splits.json` records as `n_items_without_<split>_eval`.
    """
    keep_set = np.asarray(list(keep), dtype=np.int64)
    mask = np.isin(task.target_items, keep_set)
    if not mask.any():
        raise EvalError("no targets survive the restriction — nothing to measure")

    kept_users = np.unique(task.target_users[mask])
    remap = np.full(task.n_users, -1, dtype=np.int64)
    remap[kept_users] = np.arange(len(kept_users))

    return EvalTask(
        split=task.split,
        user_ids=task.user_ids[kept_users],
        histories=[task.histories[i] for i in kept_users],
        target_users=remap[task.target_users[mask]],
        target_items=task.target_items[mask],
        n_items=task.n_items,
        item_popularity=task.item_popularity,
    )


def rank_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Top-K item ids from a score vector, best first.

    `argpartition` then sort the shortlist: O(N) rather than O(N log N) over
    the full catalog, which matters when this runs 158,685 times. Items scored
    `-inf` (already seen) are dropped and the row is padded, so a model is
    never credited for a slot it could not legally fill.
    """
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]

    legal = np.isfinite(scores[top])
    if legal.all():
        return top.astype(np.int64)

    out = np.full(k, PAD, dtype=np.int64)
    kept = top[legal]
    out[: len(kept)] = kept
    return out
