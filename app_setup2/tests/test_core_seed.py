"""Seeding, and the config file the whole pipeline is driven by."""

from __future__ import annotations

import random

import numpy as np
import pytest

from gamerec.core import config
from gamerec.core.env import repo_root
from gamerec.core.seed import DEFAULT_SEED, seed_everything

pytestmark = pytest.mark.smoke


def test_same_seed_gives_the_same_draws():
    seed_everything(123)
    first = (random.random(), np.random.rand())
    seed_everything(123)
    assert (random.random(), np.random.rand()) == first


def test_different_seeds_diverge():
    seed_everything(1)
    first = np.random.rand()
    seed_everything(2)
    assert np.random.rand() != first


def test_works_without_torch_installed():
    """core/ must import and run with only the base deps — CI has no torch."""
    assert seed_everything(7) == 7


@pytest.fixture(scope="module")
def cfg():
    return config.load(repo_root() / "configs" / "steam.yaml")


class TestSteamConfig:
    """The shipped config must actually load and hold the values the docs claim."""

    def test_loads_and_hashes(self, cfg):
        assert config.config_hash(cfg).startswith("sha1:")

    def test_seed_matches_the_default(self, cfg):
        assert cfg["seed"] == DEFAULT_SEED

    def test_full_catalog_evaluation_is_on(self, cfg):
        """Non-negotiable (Krichene-Rendle). A config that turns it off is a bug."""
        assert config.require(cfg, "eval.full_catalog") is True

    def test_both_splits_are_reported(self, cfg):
        assert set(config.require(cfg, "protocol.splits")) == {"loo", "temporal"}

    def test_sid_vocabulary_fits_the_planned_token_budget(self, cfg):
        levels = config.require(cfg, "rqvae.levels")
        size = config.require(cfg, "rqvae.codebook_size")
        assert levels * size + size <= 1024  # 3 x 256 level codes + tie-break

    def test_sliding_windows_on_and_no_example_cap(self, cfg):
        """The previous build's last-item-only 50k cap gave 0.72 examples per item."""
        assert config.require(cfg, "sidllm.sliding_windows") is True
        assert config.require(cfg, "sidllm.max_examples") is None
        assert config.require(cfg, "sidllm.epochs") >= 3

    def test_dtype_is_fp16_for_pre_ampere_kaggle_gpus(self, cfg):
        assert config.require(cfg, "sidllm.dtype") == "fp16"

    def test_day_zero_holdout_is_carved_out(self, cfg):
        assert config.require(cfg, "protocol.day_zero_holdout_items") > 0
