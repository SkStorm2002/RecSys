"""Confidence intervals and paired significance.

The failure guarded against is a claimed win that is noise. The project's rule
is "no claimed win without p < 0.05 plus a bootstrap CI", so both halves have
to be right — and `significant` has to require both, not either.
"""

from __future__ import annotations

import numpy as np
import pytest

from gamerec.evaluation import stats

pytestmark = pytest.mark.smoke


class TestBootstrapCi:
    def test_the_interval_brackets_the_mean(self):
        values = np.random.default_rng(0).normal(0.5, 0.1, 2000)
        est = stats.bootstrap_ci(values, n_samples=200)
        assert est.ci_low < est.mean < est.ci_high

    def test_a_constant_vector_has_a_zero_width_interval(self):
        est = stats.bootstrap_ci(np.full(100, 0.25), n_samples=200)
        assert est.ci_low == pytest.approx(0.25)
        assert est.ci_high == pytest.approx(0.25)

    def test_more_data_narrows_the_interval(self):
        rng = np.random.default_rng(0)
        small = stats.bootstrap_ci(rng.normal(0, 1, 100), n_samples=300)
        large = stats.bootstrap_ci(rng.normal(0, 1, 10_000), n_samples=300)
        assert (large.ci_high - large.ci_low) < (small.ci_high - small.ci_low)

    def test_it_is_reproducible_under_the_seed(self):
        values = np.random.default_rng(0).normal(0, 1, 500)
        assert stats.bootstrap_ci(values, seed=42) == stats.bootstrap_ci(values, seed=42)

    def test_an_empty_vector_is_zero_not_a_crash(self):
        est = stats.bootstrap_ci(np.array([]))
        assert est.n == 0 and est.mean == 0.0


class TestCompare:
    def test_a_real_difference_is_significant(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.20, 0.05, 3000)
        better = base + 0.05
        result = stats.compare(better, base, metric="ndcg@10", lane_a="a", lane_b="b")

        assert result.diff == pytest.approx(0.05, abs=0.01)
        assert result.p_value < 0.05
        assert result.diff_ci_low > 0
        assert result.significant

    def test_identical_lanes_are_not_significant(self):
        values = np.random.default_rng(0).normal(0.2, 0.05, 1000)
        result = stats.compare(values, values.copy(), metric="ndcg@10", lane_a="a", lane_b="b")

        assert result.diff == pytest.approx(0.0)
        assert result.n_ties == 1000
        assert not result.significant

    def test_pure_noise_is_not_significant(self):
        rng = np.random.default_rng(7)
        a, b = rng.normal(0.2, 0.05, 2000), rng.normal(0.2, 0.05, 2000)
        assert not stats.compare(a, b, metric="ndcg@10", lane_a="a", lane_b="b").significant

    def test_a_ci_spanning_zero_is_not_significant_even_at_low_p(self):
        """`significant` requires p < 0.05 AND a CI excluding zero. Both."""
        result = stats.Comparison(
            split="loo",
            metric="ndcg@10",
            lane_a="a",
            lane_b="b",
            mean_a=0.2,
            mean_b=0.2,
            diff=0.001,
            diff_ci_low=-0.002,
            diff_ci_high=0.004,
            p_value=0.001,
            n_pairs=100_000,
            n_ties=0,
        )
        assert not result.significant

    def test_ties_are_counted_and_reported(self):
        """Dropped zero-differences dilute the test; the count makes that visible."""
        a = np.array([1.0, 1.0, 1.0, 0.5])
        b = np.array([1.0, 1.0, 1.0, 0.0])
        assert stats.compare(a, b, metric="m", lane_a="a", lane_b="b").n_ties == 3

    def test_unpaired_vectors_are_rejected(self):
        with pytest.raises(ValueError, match="unpaired"):
            stats.compare(np.zeros(10), np.zeros(9), metric="m", lane_a="a", lane_b="b")

    def test_the_diff_sign_follows_lane_a_minus_lane_b(self):
        a, b = np.full(100, 0.3), np.full(100, 0.5)
        assert stats.compare(a, b, metric="m", lane_a="a", lane_b="b").diff == pytest.approx(-0.2)
