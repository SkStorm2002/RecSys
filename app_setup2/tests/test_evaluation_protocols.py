"""Building the evaluation task, and the instruments that check it.

The failure guarded against is the one that cannot be caught downstream: two
lanes scored against subtly different ground truth, producing a comparison
that is not a comparison. Also the leakage direction — a history that contains
the answer makes every model look good and nothing crashes.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gamerec.evaluation import metrics, protocols, reference, report

pytestmark = pytest.mark.smoke

N_ITEMS = 40


@pytest.fixture
def prep(tmp_path):
    """A 01_prep artifact with 3 users, hand-built so roles are obvious."""
    rows = []
    for user in (1, 2, 3):
        for pos, item in enumerate([user, user + 10, user + 20, user + 30]):
            rows.append(
                {
                    "user_id": user,
                    "item_id": item,
                    "position": pos,
                    "rev_position": 3 - pos,
                    "role_loo": ["train", "train", "val", "test"][pos],
                    "role_temporal": ["train", "train", "train", "test"][pos],
                    "is_day_zero": item == 31,
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "sequences.parquet", index=False)
    pd.DataFrame(
        {"item_id": np.arange(N_ITEMS), "n_interactions": np.arange(N_ITEMS)[::-1]}
    ).to_parquet(tmp_path / "items.parquet", index=False)
    (tmp_path / "splits.json").write_text(json.dumps({"day_zero": {"item_ids": [31]}}))
    return tmp_path


class TestLoadTask:
    def test_the_target_is_never_in_the_history(self, prep):
        """The leakage direction. A history containing the answer flatters everything."""
        task = protocols.load_task(prep, "loo")
        for row, history in enumerate(task.histories):
            targets = task.target_items[task.target_users == row]
            assert not set(history) & set(targets)

    def test_leave_one_out_history_includes_validation(self, prep):
        """At test time the model is allowed to have seen val — it exists in deployment."""
        task = protocols.load_task(prep, "loo", include_val_in_history=True)
        assert 21 in set(task.histories[0])

    def test_validation_can_be_withheld_from_the_history(self, prep):
        task = protocols.load_task(prep, "loo", include_val_in_history=False)
        assert 21 not in set(task.histories[0])

    def test_histories_are_chronological(self, prep):
        task = protocols.load_task(prep, "loo")
        assert list(task.histories[0]) == [1, 11, 21]

    def test_max_seq_len_keeps_the_most_recent_items(self, prep):
        task = protocols.load_task(prep, "loo", max_seq_len=2)
        assert list(task.histories[0]) == [11, 21]

    def test_every_user_with_a_target_is_present(self, prep):
        task = protocols.load_task(prep, "loo")
        assert list(task.user_ids) == [1, 2, 3]
        assert task.n_targets == 3

    def test_an_unknown_split_names_the_column(self, prep):
        with pytest.raises(protocols.EvalError, match="role_nope"):
            protocols.load_task(prep, "nope")


class TestRestrictToItems:
    def test_restricting_keeps_users_histories_intact(self, prep):
        """Only what counts as correct changes — the model's input must not."""
        task = protocols.load_task(prep, "loo")
        dz = protocols.day_zero_items(prep)
        narrowed = protocols.restrict_to_items(task, dz)

        assert narrowed.n_users == 1
        assert list(narrowed.target_items) == [31]
        assert list(narrowed.histories[0]) == list(task.histories[0])

    def test_restricting_to_nothing_raises_rather_than_reporting_zero(self, prep):
        """An empty target set would otherwise report a confident 0.0."""
        task = protocols.load_task(prep, "loo")
        with pytest.raises(protocols.EvalError, match="no targets survive"):
            protocols.restrict_to_items(task, [999])


class TestRankFromScores:
    def test_the_highest_score_ranks_first(self):
        scores = np.array([0.1, 0.9, 0.5])
        assert list(protocols.rank_from_scores(scores, 3)) == [1, 2, 0]

    def test_masked_items_are_dropped_and_the_row_is_padded(self):
        scores = np.array([0.1, -np.inf, 0.5])
        assert list(protocols.rank_from_scores(scores, 3)) == [2, 0, metrics.PAD]


class TestMaskSeen:
    def test_seen_items_become_unrankable(self, prep):
        task = protocols.load_task(prep, "loo")
        scores = np.ones(N_ITEMS)
        task.mask_seen(scores, 0)
        assert not np.isfinite(scores[[1, 11, 21]]).any()
        assert np.isfinite(scores[31])


class TestInstruments:
    """Rankers whose scores are arithmetic. If these are wrong, the ruler is."""

    def test_the_oracle_scores_exactly_one_on_every_metric(self, prep):
        task = protocols.load_task(prep, "loo")
        predictions = reference.oracle_ranking(task, 10)
        _, summary = report.score_lane(task, predictions, lane="oracle", k_values=(10,))

        assert summary["recall@10"]["mean"] == pytest.approx(1.0)
        assert summary["ndcg@10"]["mean"] == pytest.approx(1.0)
        assert summary["mrr@10"]["mean"] == pytest.approx(1.0)

    def test_the_oracle_scores_one_on_ndcg_with_several_targets(self):
        """The check the single-target fixture cannot make.

        An oracle that places only *one* target first reads ~0.72 NDCG on a
        multi-target split and looks like a plausible model result rather than
        a broken instrument. This is the temporal split's shape.
        """
        task = protocols.EvalTask(
            split="temporal",
            user_ids=np.array([1]),
            histories=[np.array([0])],
            target_users=np.array([0, 0, 0]),
            target_items=np.array([5, 6, 7]),
            n_items=N_ITEMS,
            item_popularity=np.ones(N_ITEMS),
        )
        _, summary = report.score_lane(
            task, reference.oracle_ranking(task, 10), lane="oracle", k_values=(10,)
        )
        assert summary["ndcg@10"]["mean"] == pytest.approx(1.0)
        assert summary["recall@10"]["mean"] == pytest.approx(1.0)

    def test_recall_hits_its_ceiling_when_targets_exceed_k(self):
        """20 targets cannot fit a top-10. NDCG normalises; Recall cannot."""
        task = protocols.EvalTask(
            split="temporal",
            user_ids=np.array([1]),
            histories=[np.empty(0, dtype=np.int64)],
            target_users=np.zeros(20, dtype=np.int64),
            target_items=np.arange(20),
            n_items=N_ITEMS,
            item_popularity=np.ones(N_ITEMS),
        )
        _, summary = report.score_lane(
            task, reference.oracle_ranking(task, 10), lane="oracle", k_values=(10,)
        )
        assert summary["ndcg@10"]["mean"] == pytest.approx(1.0)
        assert summary["recall@10"]["mean"] == pytest.approx(0.5)

    def test_oracle_filler_never_adds_an_accidental_hit(self):
        task = protocols.EvalTask(
            split="loo",
            user_ids=np.array([1]),
            histories=[np.empty(0, dtype=np.int64)],
            target_users=np.array([0]),
            target_items=np.array([N_ITEMS - 1]),
            n_items=N_ITEMS,
            item_popularity=np.ones(N_ITEMS),
        )
        predictions = reference.oracle_ranking(task, 10)
        assert (predictions[0] == N_ITEMS - 1).sum() == 1

    def test_a_random_ranker_lands_near_the_analytic_floor(self, prep):
        """Recall@K ~ k/N. Wide tolerance — 3 users is a tiny sample."""
        task = protocols.load_task(prep, "loo")
        predictions = reference.random_ranking(task, 10, seed=0)
        _, summary = report.score_lane(task, predictions, lane="random", k_values=(10,))

        floor = reference.random_floor(N_ITEMS, 10)
        assert summary["recall@10"]["mean"] < floor * 6

    def test_a_random_ranker_never_recommends_a_seen_item(self, prep):
        task = protocols.load_task(prep, "loo")
        predictions = reference.random_ranking(task, 10, seed=0)
        for row, history in enumerate(task.histories):
            assert not set(predictions[row]) & set(history)

    def test_a_random_ranker_never_repeats_an_item_in_one_list(self, prep):
        task = protocols.load_task(prep, "loo")
        predictions = reference.random_ranking(task, 10, seed=0)
        for row in predictions:
            real = [i for i in row if i != metrics.PAD]
            assert len(real) == len(set(real))

    def test_the_random_floor_is_k_over_n(self):
        assert reference.random_floor(14624, 10) == pytest.approx(0.000683, abs=1e-6)


class TestCompareLanes:
    def test_lanes_are_paired_by_user_id_not_row_order(self, prep):
        """Row order agreeing is an accident to rely on, not a guarantee."""
        task = protocols.load_task(prep, "loo")
        oracle, _ = report.score_lane(
            task, reference.oracle_ranking(task, 10), lane="oracle", k_values=(10,)
        )
        rand, _ = report.score_lane(
            task, reference.random_ranking(task, 10, seed=0), lane="random", k_values=(10,)
        )
        per_user = pd.concat([oracle, rand.iloc[::-1]], ignore_index=True)

        result = report.compare_lanes(per_user, split="loo", baseline="random")
        assert len(result) == 1
        assert result[0].lane_a == "oracle"
        assert result[0].diff == pytest.approx(1.0)
