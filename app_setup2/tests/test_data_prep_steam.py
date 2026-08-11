"""Reading the Steam corpus.

The failures guarded against here are the ones that only appear at full scale:
a chunked read that drops rows at a boundary, a user id above the sampled
maximum that indexes past the end of a mask, and a subsample that reshuffles
when you change its size — which would make a size change look like a data
change and misattribute every metric shift that followed.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gamerec.data_prep import steam

pytestmark = pytest.mark.smoke


@pytest.fixture
def corpus(tmp_path):
    """A four-file corpus small enough to reason about by hand."""
    root = tmp_path / "steam"
    root.mkdir()

    pd.DataFrame({"user_id": [1, 2, 3, 4], "products": [10] * 4, "reviews": [6, 5, 4, 1]}).to_csv(
        root / "users.csv", index=False
    )
    pd.DataFrame(
        {
            "app_id": [10, 20, 30],
            "helpful": 0,
            "funny": 0,
            "date": ["2020-01-01", "2020-02-01", "2020-03-01"],
            "is_recommended": [True, True, False],
            "hours": [1.5, 2.5, 3.5],
            "user_id": [1, 1, 2],
            "review_id": [0, 1, 2],
        }
    ).to_csv(root / "recommendations.csv", index=False)
    pd.DataFrame(
        {
            "app_id": [10, 20, 30],
            "title": ["A", "B", "C"],
            "date_release": ["2019-01-01", "2019-06-01", "2020-01-01"],
            "win": True,
            "mac": False,
            "linux": False,
            "steam_deck": True,
            "rating": ["Positive"] * 3,
            "positive_ratio": [80, 85, 90],
            "user_reviews": [100, 200, 300],
            "price_final": [9.99, 19.99, 0.0],
            "price_original": [9.99, 19.99, 0.0],
            "discount": [0.0] * 3,
        }
    ).to_csv(root / "games.csv", index=False)
    (root / "games_metadata.json").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"app_id": 10, "description": "a game", "tags": ["Action"]},
                {"app_id": 20, "description": "", "tags": ["Indie", "Action"]},
                {"app_id": 30, "description": "", "tags": []},
            ]
        )
        + "\n"
    )
    return root


class TestRawInputs:
    def test_raw_inputs_resolve_under_the_data_root(self, corpus, monkeypatch):
        """Guards the no-hardcoded-paths rule — this is the only caller of paths()."""
        monkeypatch.setenv("GAMEREC_DATA", str(corpus.parent))
        cfg = {
            "data": {
                "raw_dir": "steam",
                "users_file": "users.csv",
                "reviews_file": "recommendations.csv",
                "games_file": "games.csv",
                "metadata_file": "games_metadata.json",
            }
        }
        assert steam.raw_inputs(cfg)["reviews"] == corpus / "recommendations.csv"

    def test_a_missing_raw_file_names_the_file_and_the_root(self, corpus, monkeypatch):
        monkeypatch.setenv("GAMEREC_DATA", str(corpus.parent))
        cfg = {
            "data": {
                "raw_dir": "steam",
                "users_file": "users.csv",
                "reviews_file": "nope.csv",
                "games_file": "games.csv",
                "metadata_file": "games_metadata.json",
            }
        }
        with pytest.raises(FileNotFoundError, match=r"nope\.csv"):
            steam.raw_inputs(cfg)


class TestEligibleUsers:
    def test_only_users_at_or_above_the_minimum_are_eligible(self, corpus):
        assert list(steam.eligible_users(corpus / "users.csv", min_reviews=5)) == [1, 2]

    def test_the_result_is_sorted(self, corpus):
        out = steam.eligible_users(corpus / "users.csv", min_reviews=1)
        assert list(out) == sorted(out)


class TestSampleUsers:
    def test_subsample_is_nested_under_a_growing_n(self):
        """rng.choice reshuffles per n; permutation[:n] does not.

        Without this, re-tuning the subsample size changes *which* users you
        got, so a metric shift gets blamed on the size rather than on the swap.
        """
        pool = np.arange(1000)
        small = set(steam.sample_users(pool, n=100, seed=42))
        large = set(steam.sample_users(pool, n=200, seed=42))
        assert small.issubset(large)

    def test_subsample_is_reproducible_across_calls(self):
        pool = np.arange(1000)
        a = steam.sample_users(pool, n=50, seed=42)
        b = steam.sample_users(pool, n=50, seed=42)
        assert list(a) == list(b)
        assert list(a) != list(steam.sample_users(pool, n=50, seed=7))

    def test_asking_for_more_users_than_exist_returns_all_of_them(self):
        pool = np.arange(10)
        assert list(steam.sample_users(pool, n=99, seed=42)) == list(pool)


class TestLoadInteractions:
    def test_chunked_reading_matches_a_single_read(self, corpus):
        keep = np.array([1, 2])
        one = steam.load_interactions(
            corpus / "recommendations.csv", keep_users=keep, chunk_rows=1000
        )
        many = steam.load_interactions(
            corpus / "recommendations.csv", keep_users=keep, chunk_rows=1
        )
        pd.testing.assert_frame_equal(one, many)

    def test_a_user_above_the_sample_maximum_is_not_an_index_error(self, corpus):
        """Real user ids run past the sampled max; the mask lookup must be guarded."""
        out = steam.load_interactions(corpus / "recommendations.csv", keep_users=np.array([1]))
        assert set(out["user_id"]) == {1}

    def test_unsampled_users_are_dropped(self, corpus):
        out = steam.load_interactions(corpus / "recommendations.csv", keep_users=np.array([2]))
        assert list(out["user_id"]) == [2]

    def test_the_date_column_is_renamed_to_ts_and_parsed(self, corpus):
        out = steam.load_interactions(corpus / "recommendations.csv", keep_users=np.array([1, 2]))
        assert "ts" in out.columns and "date" not in out.columns
        assert pd.api.types.is_datetime64_any_dtype(out["ts"])


class TestLoadMetadata:
    def test_items_without_tags_or_description_are_kept_not_dropped(self, corpus):
        meta = steam.load_metadata(corpus / "games_metadata.json")
        assert len(meta) == 3
        assert meta.loc[meta["app_id"] == 30, "description"].item() == ""
        assert meta.loc[meta["app_id"] == 30, "tags"].item() == []


class TestExpectations:
    @staticmethod
    def cfg(items, sequences, tolerance=0.02):
        return {
            "data": {
                "expect_items": items,
                "expect_sequences": sequences,
                "expect_tolerance": tolerance,
            }
        }

    def test_counts_inside_the_tolerance_pass(self):
        stats = {"final.n_items": 14655, "final.n_users": 158758}
        steam._check_expectations(self.cfg(14655, 158758), stats)

    def test_counts_outside_the_tolerance_raise(self):
        stats = {"final.n_items": 9000, "final.n_users": 158758}
        with pytest.raises(steam.CorpusError, match="expect_items"):
            steam._check_expectations(self.cfg(14655, 158758), stats)

    def test_null_expectations_are_skipped(self):
        """The bootstrap path: discover the real numbers, then write them in."""
        stats = {"final.n_items": 1, "final.n_users": 1}
        steam._check_expectations(self.cfg(None, None), stats)
