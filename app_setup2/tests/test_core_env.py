"""Host detection and path resolution.

This is what makes the repo clone-and-run on Kaggle, the laptop and the Mac.
If it is wrong, a stage writes to a directory that gets wiped.
"""

from __future__ import annotations

import pytest

from gamerec.core import env
from gamerec.core.hub import HubError, push_artifact

pytestmark = pytest.mark.smoke


def test_detects_kaggle_from_its_env_var(monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert env.detect() is env.Machine.KAGGLE


def test_detects_colab_from_its_env_var(monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab")
    assert env.detect() is env.Machine.COLAB


def test_this_machine_is_local():
    assert env.detect() is env.Machine.LOCAL


def test_kaggle_separates_read_only_input_from_writable_output(monkeypatch):
    """They are different filesystems there, which is why Paths has two fields."""
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    monkeypatch.delenv("GAMEREC_DATA", raising=False)
    monkeypatch.delenv("GAMEREC_ARTIFACTS", raising=False)

    p = env.paths()
    assert p.data == env.Path("/kaggle/input")
    assert p.artifacts == env.Path("/kaggle/working/artifacts")


def test_env_vars_override_the_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("GAMEREC_DATA", str(tmp_path / "d"))
    monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path / "a"))

    p = env.paths()
    assert p.data == tmp_path / "d"
    assert p.artifacts == tmp_path / "a"


def test_repo_root_holds_the_package_and_is_cwd_independent(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = env.repo_root()
    assert (root / "src" / "gamerec").is_dir()
    assert (root / "pyproject.toml").is_file()


def test_stage_path_is_namespaced_by_dataset(monkeypatch, tmp_path):
    monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
    assert env.paths().stage("03_rqvae") == tmp_path / "steam" / "03_rqvae"


def test_stage_does_not_create_the_directory(monkeypatch, tmp_path):
    """A failed run must not leave an empty dir that looks like a finished one."""
    monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
    assert not env.paths().stage("03_rqvae").exists()


class TestHubFailsAtCallTimeNotImportTime:
    """Importing hub.py must never need a secret, so CI can import it freely.

    Each misconfiguration should name the thing that is actually missing —
    a transfer failure at the end of a 12-hour Kaggle session is the worst
    possible moment to be guessing.
    """

    @pytest.fixture
    def populated_stage(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
        stage = tmp_path / "steam" / "01_prep"
        stage.mkdir(parents=True)
        (stage / "items.parquet").write_bytes(b"stub")
        return tmp_path

    def test_missing_artifact_says_nothing_to_push(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
        with pytest.raises(HubError, match="nothing to push"):
            push_artifact("01_prep")

    def test_missing_repo_names_the_repo_vars(self, monkeypatch, populated_stage):
        monkeypatch.delenv("GAMEREC_HUB_REPO", raising=False)
        monkeypatch.delenv("HF_USERNAME", raising=False)
        with pytest.raises(HubError, match="GAMEREC_HUB_REPO"):
            push_artifact("01_prep")

    def test_missing_token_names_the_token(self, monkeypatch, populated_stage):
        monkeypatch.setenv("GAMEREC_HUB_REPO", "someone/gamerec-artifacts")
        monkeypatch.delenv("HF_TOKEN", raising=False)
        with pytest.raises(HubError, match="HF_TOKEN"):
            push_artifact("01_prep")

    def test_username_alone_is_enough_to_build_the_repo_id(self, monkeypatch, populated_stage):
        """The convenience path: HF_USERNAME + the default repo name."""
        monkeypatch.delenv("GAMEREC_HUB_REPO", raising=False)
        monkeypatch.setenv("HF_USERNAME", "someone")
        monkeypatch.delenv("HF_TOKEN", raising=False)
        # Gets past repo resolution and fails on the token instead.
        with pytest.raises(HubError, match="HF_TOKEN"):
            push_artifact("01_prep")
