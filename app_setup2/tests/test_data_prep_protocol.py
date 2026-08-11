"""The preprocessing rules.

Every failure guarded against here is silent. A k-core that runs once instead
of to a fixpoint still returns a DataFrame. A leave-one-out split that leaks
the target still trains. A day-zero holdout that deletes its own evaluation
rows still reports a number — 0.0, confidently, for the wrong reason.

None of these crash, and all of them produce a plausible metric. That is why
this file exists and why it is the largest test file in the project.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from gamerec.data_prep import protocol

pytestmark = pytest.mark.smoke


def frame(pairs, ts=None):
    """(user, item) pairs -> a frame with timestamps and a tiebreak column."""
    users, items = zip(*pairs, strict=True)
    n = len(pairs)
    return pd.DataFrame(
        {
            "user_id": list(users),
            "item_id": list(items),
            "ts": pd.to_datetime(
                ts if ts is not None else [f"2020-01-{i % 28 + 1:02d}" for i in range(n)]
            ),
            "review_id": range(n),
        }
    )


class TestDedupe:
    def test_dedupe_collapses_only_consecutive_repeats(self):
        """`drop_duplicates` would give A B, deleting a genuine re-acquisition."""
        df = frame([(1, "A"), (1, "A"), (1, "A"), (1, "B"), (1, "A")])
        assert list(protocol.dedupe_consecutive(df)["item_id"]) == ["A", "B", "A"]

    def test_dedupe_does_not_bridge_two_users(self):
        """A bare shift() drops user 2's first row when it matches user 1's last."""
        df = frame([(1, "A"), (1, "X"), (2, "X"), (2, "B")])
        out = protocol.dedupe_consecutive(df)
        assert len(out) == 4
        assert list(out[out["user_id"] == 2]["item_id"]) == ["X", "B"]

    def test_dedupe_of_an_empty_frame_keeps_its_columns(self):
        empty = frame([(1, "A")]).iloc[:0]
        assert list(protocol.dedupe_consecutive(empty).columns) == list(empty.columns)


class TestKCore:
    def test_five_core_converges_to_a_simultaneous_fixpoint(self):
        """Dropping items pushes users under, which pushes more items under.

        On the real corpus a single pass leaves 1,298 users below 5.
        """
        rows = [(u, f"pop{i}") for u in range(10) for i in range(6)]
        rows += [(99, f"rare{i}") for i in range(6)]  # 6 items seen once each
        rows += [(u, "rare0") for u in range(3)]

        out, iters = protocol.k_core(frame(rows), min_user=5, min_item=5)

        assert iters >= 2, "a fixpoint on this frame cannot be reached in one pass"
        assert (out["user_id"].value_counts() >= 5).all()
        assert (out["item_id"].value_counts() >= 5).all()

    def test_five_core_stops_rather_than_looping_forever(self):
        df = frame([(u, f"i{u}") for u in range(10)])
        with pytest.raises(protocol.ProtocolError, match="did not converge"):
            protocol.k_core(df, min_user=5, min_item=5, max_iters=1)

    def test_five_core_can_empty_a_frame_without_crashing(self):
        out, _ = protocol.k_core(frame([(1, "A"), (2, "B")]), min_user=5, min_item=5)
        assert out.empty

    def test_thresholds_below_one_are_rejected(self):
        with pytest.raises(protocol.ProtocolError, match="must be >= 1"):
            protocol.k_core(frame([(1, "A")]), min_user=0, min_item=5)


class TestPositions:
    def test_positions_follow_time_not_row_order(self):
        df = frame([(1, "C"), (1, "A"), (1, "B")], ts=["2020-03-01", "2020-01-01", "2020-02-01"])
        out = protocol.assign_positions(df)
        assert list(out["item_id"]) == ["A", "B", "C"]
        assert list(out["position"]) == [0, 1, 2]

    def test_rev_position_zero_is_the_last_interaction(self):
        out = protocol.assign_positions(frame([(1, "A"), (1, "B"), (1, "C")]))
        assert out.loc[out["rev_position"] == 0, "item_id"].item() == "C"
        assert list(out["n_user"]) == [3, 3, 3]

    def test_same_day_interactions_are_ordered_by_the_tiebreak_column(self):
        """Steam dates have day resolution; without this the LOO target varies."""
        df = pd.DataFrame(
            {
                "user_id": [1, 1, 1],
                "item_id": ["C", "A", "B"],
                "ts": pd.to_datetime(["2020-01-01"] * 3),
                "review_id": [30, 10, 20],
            }
        )
        out = protocol.assign_positions(df)
        assert list(out["item_id"]) == ["A", "B", "C"]


class TestDensifyIds:
    def test_item_ids_are_dense_and_contiguous_from_zero(self):
        """A gap misaligns every item_emb.npy row from stage 02 onward."""
        dense, lookup = protocol.densify_ids([900, 10, 900, 55])
        assert sorted(set(dense)) == [0, 1, 2]
        assert list(lookup) == [10, 55, 900]
        assert [lookup[d] for d in dense] == [900, 10, 900, 55]


class TestSplits:
    def test_leave_one_out_train_never_contains_the_test_target(self):
        df = protocol.assign_positions(frame([(1, c) for c in "ABCDE"]))
        df["role"] = protocol.loo_roles(df)

        target = df.loc[df["role"] == protocol.TEST, "item_id"].item()
        train = df[df["role"] == protocol.TRAIN]
        assert target == "E"
        assert target not in set(train["item_id"])
        assert df.loc[df["role"] == protocol.VAL, "item_id"].item() == "D"

    def test_leave_one_out_target_is_chronologically_last_not_row_last(self):
        df = frame([(1, "LAST"), (1, "FIRST")], ts=["2021-01-01", "2020-01-01"])
        df = protocol.assign_positions(df)
        df["role"] = protocol.loo_roles(df)
        assert df.loc[df["role"] == protocol.TEST, "item_id"].item() == "LAST"

    def test_every_train_row_precedes_every_test_row_in_the_temporal_split(self):
        df = frame([(u, "A") for u in range(10)], ts=[f"2020-01-{i + 1:02d}" for i in range(10)])
        cutoff = protocol.temporal_cutoff(df, quantile=0.7)
        roles = protocol.temporal_roles(df, cutoff=cutoff)
        assert df.loc[roles == protocol.TRAIN, "ts"].max() <= cutoff
        assert df.loc[roles == protocol.TEST, "ts"].min() > cutoff

    def test_temporal_cutoff_is_a_quantile_of_interactions_not_of_users(self):
        """One heavy user must move the cutoff as much as his interaction count."""
        heavy = frame([(1, "A")] * 90, ts=["2020-01-01"] * 90)
        light = frame(
            [(u, "B") for u in range(2, 12)], ts=[f"2021-01-{i + 1:02d}" for i in range(10)]
        )
        cutoff = protocol.temporal_cutoff(pd.concat([heavy, light]), quantile=0.5)
        assert cutoff.year == 2020

    def test_a_quantile_outside_the_open_unit_interval_is_rejected(self):
        with pytest.raises(protocol.ProtocolError, match="strictly between 0 and 1"):
            protocol.temporal_cutoff(frame([(1, "A")]), quantile=1.0)


class TestDayZeroHoldout:
    def test_day_zero_items_have_zero_training_rows(self):
        df = protocol.assign_positions(frame([(1, c) for c in "ABCDE"]))
        roles = protocol.apply_day_zero_holdout(protocol.loo_roles(df), df["item_id"] == "B")
        assert not ((roles == protocol.TRAIN) & (df["item_id"] == "B")).any()

    def test_day_zero_evaluation_interactions_are_retained_not_deleted(self):
        """The trap: dropping every day-zero row leaves nothing to measure.

        Day-zero recall would then be computed over an empty set and come back
        as a confident 0.0 — looking merely disappointing rather than broken.
        """
        df = protocol.assign_positions(frame([(1, c) for c in "ABCDE"]))
        loo = protocol.loo_roles(df)
        # 'B' sits mid-sequence (train), 'E' is the test target.
        roles = protocol.apply_day_zero_holdout(loo, df["item_id"].isin(["B", "E"]))

        assert len(roles) == len(df), "no rows may be deleted"
        assert roles[df["item_id"] == "B"].item() == protocol.HOLDOUT_EXCLUDED
        assert roles[df["item_id"] == "E"].item() == protocol.TEST
        assert (roles == protocol.TEST).sum() == (loo == protocol.TEST).sum()

    def test_a_non_day_zero_row_is_never_touched(self):
        df = protocol.assign_positions(frame([(1, c) for c in "ABCDE"]))
        loo = protocol.loo_roles(df)
        roles = protocol.apply_day_zero_holdout(loo, np.zeros(len(df), dtype=bool))
        assert list(roles) == list(loo)


class TestDayZeroSampling:
    @staticmethod
    def catalog(n=400):
        """n items, increasing popularity, increasing release recency."""
        return {
            "item_id": np.arange(n),
            "recency_key": np.arange(n),
            "popularity": np.arange(n) + 5,
            "eligible": np.ones(n, dtype=bool),
        }

    def test_sampling_is_stratified_across_popularity_bands(self):
        ids, band = protocol.sample_day_zero(
            **self.catalog(), n_items=40, pool=200, bands=4, seed=42
        )
        assert len(ids) == 40
        counts = pd.Series(band).value_counts()
        assert set(counts.index) == {0, 1, 2, 3}
        assert (counts == 10).all()

        medians = [np.median(ids[band == b]) for b in range(4)]
        assert medians == sorted(medians), "bands must separate by popularity"

    def test_sampling_is_deterministic_under_the_seed(self):
        a, _ = protocol.sample_day_zero(**self.catalog(), n_items=40, pool=200, bands=4, seed=42)
        b, _ = protocol.sample_day_zero(**self.catalog(), n_items=40, pool=200, bands=4, seed=42)
        c, _ = protocol.sample_day_zero(**self.catalog(), n_items=40, pool=200, bands=4, seed=7)
        assert list(a) == list(b)
        assert list(a) != list(c)

    def test_sampling_draws_only_from_the_newest_pool(self):
        ids, _ = protocol.sample_day_zero(**self.catalog(), n_items=40, pool=100, bands=4, seed=42)
        assert ids.min() >= 300, "the pool is the 100 most recent of 400 items"

    def test_sampling_excludes_items_without_text(self):
        """No description and no tags means nothing for the encoder to read."""
        cat = self.catalog()
        cat["eligible"][300:] = False
        ids, _ = protocol.sample_day_zero(**cat, n_items=40, pool=100, bands=4, seed=42)
        assert ids.max() < 300

    def test_a_pool_covering_the_whole_catalog_warns(self):
        """Otherwise "newest" silently becomes "any" and the claim changes name."""
        with pytest.warns(UserWarning, match="recency filter did nothing"):
            protocol.sample_day_zero(**self.catalog(400), n_items=40, pool=400, bands=4, seed=42)

    def test_a_pool_that_bites_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            protocol.sample_day_zero(**self.catalog(400), n_items=40, pool=100, bands=4, seed=42)

    def test_items_without_a_recency_key_never_enter_the_newest_pool(self):
        """An unknown release date is not evidence of recency."""
        cat = self.catalog(400)
        cat["recency_key"] = cat["recency_key"].astype("float64")
        cat["recency_key"][:50] = np.nan
        ids, _ = protocol.sample_day_zero(**cat, n_items=40, pool=100, bands=4, seed=42)
        assert not set(ids) & set(range(50))

    def test_sampling_refuses_a_pool_too_small_to_stratify(self):
        with pytest.raises(protocol.ProtocolError, match="smaller than n_items"):
            protocol.sample_day_zero(**self.catalog(), n_items=40, pool=20, bands=4, seed=42)

    def test_sampling_refuses_an_indivisible_band_count(self):
        with pytest.raises(protocol.ProtocolError, match="not divisible"):
            protocol.sample_day_zero(**self.catalog(), n_items=41, pool=200, bands=4, seed=42)

    def test_sampling_refuses_when_too_few_items_are_eligible(self):
        cat = self.catalog()
        cat["eligible"][:] = False
        cat["eligible"][:10] = True
        with pytest.raises(protocol.ProtocolError, match="eligible items"):
            protocol.sample_day_zero(**cat, n_items=40, pool=200, bands=4, seed=42)


class TestUserHistories:
    def test_history_is_chronological_per_user(self):
        df = protocol.assign_positions(frame([(1, 10), (1, 20), (2, 30)]))
        assert protocol.user_histories(df, role_col=None) == {1: [10, 20], 2: [30]}

    def test_history_can_be_filtered_to_training_rows_only(self):
        df = protocol.assign_positions(frame([(1, i) for i in range(5)]))
        df["role_loo"] = protocol.loo_roles(df)
        assert protocol.user_histories(df, role_col="role_loo") == {1: [0, 1, 2]}

    def test_max_len_keeps_the_most_recent_items(self):
        """Truncating from the front would discard the signal nearest the target."""
        df = protocol.assign_positions(frame([(1, i) for i in range(10)]))
        assert protocol.user_histories(df, role_col=None, max_len=3) == {1: [7, 8, 9]}


class TestGini:
    def test_an_even_distribution_scores_zero(self):
        assert protocol.gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)

    def test_a_concentrated_distribution_scores_near_one(self):
        counts = np.zeros(100)
        counts[0] = 1000
        assert protocol.gini(counts) > 0.98

    def test_an_empty_distribution_is_zero_not_a_nan(self):
        assert protocol.gini(np.array([])) == 0.0
