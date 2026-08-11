"""Ranking metrics.

A metric bug does not crash — it produces a number, and every conclusion in the
project is drawn from that number. `01_ARCHITECTURE.md` §6 names "NDCG matching
a hand-computed value" as a required test, so the values below are worked out
by hand in the docstrings rather than taken from the implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from gamerec.evaluation import metrics

pytestmark = pytest.mark.smoke

N_ITEMS = 100


def build(predictions, targets):
    """Ranked lists plus per-user target lists -> (hits, n_targets)."""
    predictions = np.asarray(predictions, dtype=np.int64)
    users = np.concatenate([[u] * len(t) for u, t in enumerate(targets)]).astype(np.int64)
    items = np.concatenate(targets).astype(np.int64)
    hits = metrics.hits_matrix(predictions, users, items, N_ITEMS)
    return hits, metrics.n_targets_per_user(users, len(predictions))


class TestHitsMatrix:
    def test_a_hit_is_found_at_the_position_it_occupies(self):
        hits, _ = build([[7, 3, 9]], [[3]])
        assert list(hits[0]) == [False, True, False]

    def test_one_users_target_is_not_a_hit_for_another(self):
        """The key-packing trick must not let user 0's answer match user 1's row."""
        hits, _ = build([[5, 1], [5, 2]], [[5], [2]])
        assert list(hits[0]) == [True, False]
        assert list(hits[1]) == [False, True]

    def test_padding_never_counts_as_a_hit(self):
        """PAD=-1 packs to a key that could otherwise collide with a real one."""
        hits, _ = build([[4, metrics.PAD, metrics.PAD]], [[4]])
        assert list(hits[0]) == [True, False, False]

    def test_a_user_with_no_targets_has_no_hits(self):
        hits, n = build([[1, 2], [3, 4]], [[1], []])
        assert not hits[1].any()
        assert list(n) == [1, 0]


class TestRecall:
    def test_a_single_target_found_scores_one(self):
        hits, n = build([[9, 4, 2]], [[4]])
        assert metrics.recall_at_k(hits, n, 3)[0] == pytest.approx(1.0)

    def test_a_target_outside_k_does_not_count(self):
        hits, n = build([[9, 4, 2]], [[2]])
        assert metrics.recall_at_k(hits, n, 2)[0] == pytest.approx(0.0)
        assert metrics.recall_at_k(hits, n, 3)[0] == pytest.approx(1.0)

    def test_recall_denominator_is_the_full_target_count(self):
        """2 of 4 targets found -> 0.5, not 1.0. The ceiling at K<targets is real."""
        hits, n = build([[1, 2, 8, 9]], [[1, 2, 30, 40]])
        assert metrics.recall_at_k(hits, n, 4)[0] == pytest.approx(0.5)

    def test_a_user_with_no_targets_scores_zero_not_nan(self):
        hits, n = build([[1, 2]], [[]])
        assert metrics.recall_at_k(hits, n, 2)[0] == 0.0


class TestNdcg:
    def test_a_hit_at_rank_one_scores_exactly_one(self):
        hits, n = build([[5, 1, 2]], [[5]])
        assert metrics.ndcg_at_k(hits, n, 3)[0] == pytest.approx(1.0)

    def test_a_hit_at_rank_two_matches_the_hand_computed_value(self):
        """DCG = 1/log2(3) = 0.63093; IDCG = 1/log2(2) = 1. NDCG = 0.63093."""
        hits, n = build([[1, 5, 2]], [[5]])
        assert metrics.ndcg_at_k(hits, n, 3)[0] == pytest.approx(0.6309297535714575, abs=1e-12)

    def test_a_hit_at_rank_ten_matches_the_documented_0_289(self):
        """00_SCOPE.md states rank 10 scores 0.289. 1/log2(11) = 0.289065."""
        hits, n = build([[*range(20, 29), 5]], [[5]])
        assert metrics.ndcg_at_k(hits, n, 10)[0] == pytest.approx(0.2890648263178879, abs=1e-12)

    def test_two_targets_found_first_and_third_matches_hand_computation(self):
        """DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5.
        IDCG for 2 targets = 1/log2(2) + 1/log2(3) = 1 + 0.63093 = 1.63093.
        NDCG = 1.5 / 1.63093 = 0.919721.
        """
        hits, n = build([[5, 1, 7, 2]], [[5, 7]])
        assert metrics.ndcg_at_k(hits, n, 4)[0] == pytest.approx(0.9197207891481876, abs=1e-12)

    def test_idcg_uses_min_of_targets_and_k(self):
        """4 targets but K=2: a perfect top-2 must still score 1.0, not 0.5."""
        hits, n = build([[1, 2, 8, 9]], [[1, 2, 3, 4]])
        assert metrics.ndcg_at_k(hits, n, 2)[0] == pytest.approx(1.0)

    def test_a_complete_miss_scores_zero(self):
        hits, n = build([[1, 2, 3]], [[99]])
        assert metrics.ndcg_at_k(hits, n, 3)[0] == 0.0


class TestMrr:
    def test_mrr_uses_the_first_hit_only(self):
        """Hits at ranks 2 and 3 -> 1/2, not 1/2 + 1/3."""
        hits, _ = build([[9, 5, 7]], [[5, 7]])
        assert metrics.mrr_at_k(hits, 3)[0] == pytest.approx(0.5)

    def test_a_hit_outside_k_scores_zero(self):
        hits, _ = build([[9, 8, 5]], [[5]])
        assert metrics.mrr_at_k(hits, 2)[0] == 0.0

    def test_rank_one_scores_one(self):
        hits, _ = build([[5, 9]], [[5]])
        assert metrics.mrr_at_k(hits, 2)[0] == pytest.approx(1.0)


class TestBeyondAccuracy:
    def test_coverage_counts_distinct_items_not_slots(self):
        predictions = np.array([[1, 2], [1, 2], [1, 3]], dtype=np.int64)
        assert metrics.coverage(predictions, n_items=10, k=2) == pytest.approx(0.3)

    def test_coverage_ignores_padding(self):
        predictions = np.array([[1, metrics.PAD]], dtype=np.int64)
        assert metrics.coverage(predictions, n_items=10, k=2) == pytest.approx(0.1)

    def test_recommending_one_item_to_everyone_is_maximally_unequal(self):
        predictions = np.full((50, 1), 3, dtype=np.int64)
        assert metrics.recommendation_gini(predictions, n_items=100, k=1) > 0.98

    def test_spreading_recommendations_evenly_scores_near_zero(self):
        predictions = np.arange(100, dtype=np.int64).reshape(100, 1)
        assert metrics.recommendation_gini(predictions, n_items=100, k=1) == pytest.approx(0.0)

    def test_recommending_the_most_popular_item_scores_pop_rank_zero(self):
        popularity = np.array([500, 100, 10, 1])
        predictions = np.array([[0]], dtype=np.int64)
        assert metrics.mean_popularity_rank(predictions, popularity, k=1) == pytest.approx(0.0)

    def test_recommending_the_rarest_item_scores_pop_rank_one(self):
        popularity = np.array([500, 100, 10, 1])
        predictions = np.array([[3]], dtype=np.int64)
        assert metrics.mean_popularity_rank(predictions, popularity, k=1) == pytest.approx(1.0)


class TestGini:
    def test_an_even_distribution_scores_zero(self):
        assert metrics.gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)

    def test_an_empty_distribution_is_zero_not_a_nan(self):
        assert metrics.gini(np.array([])) == 0.0
