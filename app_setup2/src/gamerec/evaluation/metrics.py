"""Ranking metrics, as pure functions over a hits matrix.

Every accuracy metric here is a function of one thing: **which of the top-K
recommendations were correct**. Compute that boolean matrix once and Recall,
NDCG and MRR all fall out of it cheaply.

Two properties this module is built around:

**Full catalog, always.** Nothing here samples negatives. Krichene & Rendle
(KDD 2020) showed sampled metrics do not preserve "model A beats model B", not
even in expectation, so a sampled number cannot support any comparison this
project wants to make. At 14,624 items full scoring is one matmul; there is no
cost argument and therefore no excuse.

**A user can have more than one correct answer.** Leave-one-out gives exactly
one, but the temporal split averages 2.47 and reaches 185. Metrics that quietly
assume a single target silently misreport the temporal column, so every
function here takes a target *set*.
"""

from __future__ import annotations

import numpy as np

# Recommending an item the user already has is not a recommendation. Ranked
# lists arrive already filtered, padded with this where a model returned fewer
# than K items.
PAD = -1


def hits_matrix(
    predictions: np.ndarray,
    target_users: np.ndarray,
    target_items: np.ndarray,
    n_items: int,
) -> np.ndarray:
    """`(n_users, K)` boolean: was prediction *j* for user *i* correct?

    `predictions[i]` is user *i*'s ranked item ids, best first, padded with
    `PAD`. `target_users` indexes rows of `predictions`; `target_items` is the
    matching item id.

    Membership is tested by packing `(user, item)` into a single integer key and
    binary-searching a sorted array of the true keys — 3 M lookups in
    milliseconds, with no scipy and no per-user Python loop.
    """
    n_users, k = predictions.shape
    keys = np.sort(target_users.astype(np.int64) * n_items + target_items.astype(np.int64))

    rows = np.arange(n_users, dtype=np.int64)[:, None]
    pred_keys = rows * n_items + predictions.astype(np.int64)

    idx = np.clip(np.searchsorted(keys, pred_keys), 0, max(len(keys) - 1, 0))
    hits = (keys[idx] == pred_keys) if len(keys) else np.zeros((n_users, k), dtype=bool)
    # A pad slot can otherwise collide with a real key from the previous user.
    return hits & (predictions != PAD)


def n_targets_per_user(target_users: np.ndarray, n_users: int) -> np.ndarray:
    """How many correct answers each user has. The denominator for Recall."""
    return np.bincount(target_users, minlength=n_users)


def recall_at_k(hits: np.ndarray, n_targets: np.ndarray, k: int) -> np.ndarray:
    """Per-user fraction of the correct answers that appear in the top K.

    The denominator is the user's full target count, so a user with 185 targets
    cannot exceed 10/185 at K=10. That ceiling is real and is why **NDCG is the
    headline metric** on the temporal split — it normalises by the best
    achievable ranking instead.
    """
    found = hits[:, :k].sum(axis=1)
    return np.divide(found, n_targets, out=np.zeros(len(hits)), where=n_targets > 0)


def ndcg_at_k(hits: np.ndarray, n_targets: np.ndarray, k: int) -> np.ndarray:
    """Per-user NDCG@K — position-discounted, normalised to [0, 1].

    A hit at rank 1 scores 1.0, at rank 10 scores 0.289. The ideal ranking puts
    `min(n_targets, k)` hits in the top slots, and dividing by that is what
    makes users with different target counts comparable.
    """
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits[:, :k] * discount).sum(axis=1)

    ideal = np.concatenate([[0.0], np.cumsum(discount)])
    idcg = ideal[np.minimum(n_targets, k)]
    return np.divide(dcg, idcg, out=np.zeros(len(hits)), where=idcg > 0)


def mrr_at_k(hits: np.ndarray, k: int) -> np.ndarray:
    """Per-user reciprocal rank of the **first** correct answer, 0 if none."""
    window = hits[:, :k]
    any_hit = window.any(axis=1)
    first = window.argmax(axis=1)
    return np.where(any_hit, 1.0 / (first + 1.0), 0.0)


def coverage(predictions: np.ndarray, n_items: int, k: int) -> float:
    """Fraction of the catalog that gets recommended to anyone.

    A model with strong NDCG and 2% coverage has found a few hundred safe bets
    and abandoned the rest of the catalog. That is a different product, and the
    accuracy number alone will not tell you.
    """
    shown = predictions[:, :k]
    return float(len(np.unique(shown[shown != PAD])) / n_items)


def gini(counts: np.ndarray) -> float:
    """Inequality of a distribution: 0 is perfectly even, 1 is all on one item.

    Used two ways — over item popularity in the corpus (stage 01) and over
    recommendation frequency (here). A model whose recommendation Gini exceeds
    the corpus Gini has *amplified* popularity bias rather than inherited it.
    """
    x = np.sort(np.asarray(counts, dtype="float64"))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * (index * x).sum()) / (n * x.sum()) - (n + 1.0) / n)


def recommendation_gini(predictions: np.ndarray, n_items: int, k: int) -> float:
    """Gini over how often each catalog item is recommended.

    Counted over the whole catalog including never-recommended items, so this
    and `coverage` describe the same skew from two directions.
    """
    shown = predictions[:, :k]
    return gini(np.bincount(shown[shown != PAD], minlength=n_items))


def mean_popularity_rank(
    predictions: np.ndarray,
    item_popularity: np.ndarray,
    k: int,
) -> float:
    """Average popularity percentile of what gets recommended, 0 = most popular.

    The popularity floor scores ~0 by construction. A model near 0 has largely
    relearned that popular things are popular, whatever its NDCG says.
    """
    order = np.argsort(np.argsort(-item_popularity))
    percentile = order / max(len(item_popularity) - 1, 1)

    shown = predictions[:, :k]
    valid = shown[shown != PAD]
    return float(percentile[valid].mean()) if len(valid) else 0.0
