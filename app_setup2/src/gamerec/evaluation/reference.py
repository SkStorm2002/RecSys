"""Rankers whose scores are known before you run them.

**These are instruments, not baselines.** The eval harness is written in phase 1,
before any model exists, which raises an obvious question: how do you know a
harness with nothing to measure is correct?

By measuring things whose answer is arithmetic:

- **Oracle** puts a correct answer first, so every metric must read exactly
  1.000. Anything less is a bug in the harness, not a property of a model.
- **Random** draws uniformly from the legal catalog, so Recall@K must land at
  roughly K/N — about 0.00068 at K=10 over 14,624 items. This is also the
  literal *random floor* that `02_CLAIMS.md` says the day-zero claim dies at,
  so it is worth having measured rather than assumed.

Neither appears in a results table as a model. The popularity floor is a real
baseline and arrives in stage 3; these two only ever check the ruler.
"""

from __future__ import annotations

import numpy as np

from gamerec.evaluation.metrics import PAD
from gamerec.evaluation.protocols import EvalTask


def oracle_ranking(task: EvalTask, k: int) -> np.ndarray:
    """The best ranking that exists: every target the top-K can hold, first.

    **NDCG@K must read exactly 1.000 on both splits.** That is the sharp check,
    because NDCG divides by the ideal ranking — and getting that ideal wrong
    for users with several targets is the easiest way to misreport the temporal
    column, where users average 2.47 targets and reach 185.

    **Recall@K deliberately will not read 1.000 on the temporal split**, and
    that is not a bug: a user with 20 targets cannot have more than 10 of them
    in a top-10. Seeing the two metrics disagree here is the ceiling effect
    documented in `metrics.recall_at_k` showing up as a measurement.

    Filler comes from the catalog tail and is checked against the user's own
    targets, so it can never accidentally add a hit and hide an off-by-one.
    """
    predictions = np.full((task.n_users, k), PAD, dtype=np.int64)

    targets_of: list[list[int]] = [[] for _ in range(task.n_users)]
    for row, item in zip(task.target_users, task.target_items, strict=True):
        targets_of[row].append(int(item))

    tail = np.arange(task.n_items - 1, -1, -1, dtype=np.int64)[: k + 1]
    for row, targets in enumerate(targets_of):
        if not targets:
            continue
        take = targets[:k]
        predictions[row, : len(take)] = take

        gap = k - len(take)
        if gap:
            seen = set(targets)
            filler = [i for i in tail if i not in seen][:gap]
            predictions[row, len(take) : len(take) + len(filler)] = filler
    return predictions


def random_ranking(task: EvalTask, k: int, *, seed: int = 42) -> np.ndarray:
    """Uniform draw from the items the user has not already seen.

    Recall@K should land near `k / n_items`. It is drawn without replacement
    per user because a ranked list containing the same game twice is not a
    ranked list — and a model that did that would score misleadingly well.
    """
    rng = np.random.default_rng(seed)
    predictions = np.full((task.n_users, k), PAD, dtype=np.int64)

    for row in range(task.n_users):
        scores = rng.random(task.n_items)
        task.mask_seen(scores, row)
        top = np.argpartition(-scores, min(k, task.n_items) - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        legal = top[np.isfinite(scores[top])]
        predictions[row, : len(legal)] = legal
    return predictions


def random_floor(n_items: int, k: int) -> float:
    """The Recall@K a uniform ranker earns in expectation, for a single target.

    The analytic value the empirical random lane is checked against, and the
    number the day-zero claim is killed at.
    """
    return min(k, n_items) / n_items
