"""Artifact transfer between machines, and the verification that guards it.

Two distinct failures are guarded against here.

**Misconfiguration** should name the thing that is actually missing. A transfer
that fails at the end of a 12-hour Kaggle session is the worst possible moment
to be guessing which env var is wrong.

**Silent corruption** is the serious one. A truncated `sequences.parquet` loads
in pandas without complaint, and the next stage trains on it. Nothing crashes;
only a metric comes out wrong, weeks later, with no obvious cause. Every
transfer is hash-checked against the manifest so that becomes an error instead.

Nothing here touches the network.
"""

from __future__ import annotations

import pytest

from gamerec.core import hub, manifest
from gamerec.core.hub import HubError

pytestmark = pytest.mark.smoke


@pytest.fixture
def artifact(monkeypatch, tmp_path):
    """A complete, valid 01_prep artifact — files plus a real manifest."""
    monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
    stage = tmp_path / "steam" / "01_prep"
    stage.mkdir(parents=True)
    (stage / "items.parquet").write_bytes(b"items-content")
    (stage / "stats.json").write_text('{"final.n_items": 14624}\n')
    manifest.Manifest(stage="01_prep", config_hash="sha1:abc", seed=42).write(stage)
    return stage


@pytest.fixture
def no_cached_login(monkeypatch):
    """Pretend `huggingface-cli login` was never run.

    Without this the token tests pass or fail depending on whose laptop they
    run on, which is worse than not having them.
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)


class TestVerifyArtifact:
    """The check that makes a transfer trustworthy. Purely local."""

    def test_an_untouched_artifact_has_no_problems(self, artifact):
        assert hub.verify_artifact("01_prep") == []

    def test_a_truncated_file_is_caught(self, artifact):
        """The silent killer — pandas reads a truncated parquet happily."""
        (artifact / "items.parquet").write_bytes(b"items-cont")
        assert hub.verify_artifact("01_prep") == [
            "corrupt: items.parquet (hash differs from the manifest)"
        ]

    def test_a_missing_file_is_caught(self, artifact):
        (artifact / "stats.json").unlink()
        assert hub.verify_artifact("01_prep") == ["missing: stats.json"]

    def test_a_file_the_manifest_does_not_record_is_caught(self, artifact):
        """It will not survive a round-trip, so it must not be trusted."""
        (artifact / "scratch.txt").write_text("hand-edited")
        assert hub.verify_artifact("01_prep") == [
            "unrecorded: scratch.txt (not in the manifest; will not round-trip)"
        ]

    def test_several_problems_are_all_reported(self, artifact):
        (artifact / "stats.json").unlink()
        (artifact / "items.parquet").write_bytes(b"different")
        assert len(hub.verify_artifact("01_prep")) == 2

    def test_a_directory_with_no_manifest_is_not_an_artifact(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
        (tmp_path / "steam" / "01_prep").mkdir(parents=True)
        assert "was not written by a stage" in hub.verify_artifact("01_prep")[0]

    def test_a_missing_directory_says_so(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
        assert "does not exist" in hub.verify_artifact("01_prep")[0]

    def test_the_manifest_itself_is_not_flagged_as_unrecorded(self, artifact):
        """It cannot hash itself, so it is excluded from its own outputs."""
        assert (artifact / manifest.MANIFEST_NAME).is_file()
        assert hub.verify_artifact("01_prep") == []


class TestPushRefusesBadInput:
    """Verification runs before the client is built, so these need no network."""

    def test_a_corrupt_artifact_is_refused_before_any_network_call(self, artifact, monkeypatch):
        monkeypatch.setenv("GAMEREC_HUB_REPO", "someone/repo")
        monkeypatch.setenv("HF_TOKEN", "fake")
        (artifact / "items.parquet").write_bytes(b"tampered")

        with pytest.raises(HubError, match="refusing to push"):
            hub.push_artifact("01_prep")

    def test_the_refusal_names_the_offending_file(self, artifact, monkeypatch):
        monkeypatch.setenv("GAMEREC_HUB_REPO", "someone/repo")
        monkeypatch.setenv("HF_TOKEN", "fake")
        (artifact / "items.parquet").write_bytes(b"tampered")

        with pytest.raises(HubError, match=r"items\.parquet"):
            hub.push_artifact("01_prep")

    def test_verification_can_be_waived_deliberately(self, artifact, monkeypatch):
        """An escape hatch, but it must get past verify to a real hub error."""
        monkeypatch.delenv("GAMEREC_HUB_REPO", raising=False)
        monkeypatch.delenv("HF_USERNAME", raising=False)
        (artifact / "items.parquet").write_bytes(b"tampered")

        with pytest.raises(HubError, match="GAMEREC_HUB_REPO"):
            hub.push_artifact("01_prep", verify=False)

    def test_a_missing_artifact_says_nothing_to_push(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GAMEREC_ARTIFACTS", str(tmp_path))
        with pytest.raises(HubError, match="nothing to push"):
            hub.push_artifact("01_prep")


class TestCredentialsFailAtCallTimeNotImportTime:
    """Importing hub.py must never need a secret, so CI can import it freely."""

    def test_the_module_imports_without_any_credentials(self, monkeypatch):
        for var in ("HF_TOKEN", "HF_USERNAME", "GAMEREC_HUB_REPO"):
            monkeypatch.delenv(var, raising=False)
        import gamerec.core.hub as reimported

        assert reimported.DEFAULT_REPO == "gamerec-artifacts"

    def test_missing_repo_names_the_repo_vars(self, artifact, monkeypatch):
        monkeypatch.delenv("GAMEREC_HUB_REPO", raising=False)
        monkeypatch.delenv("HF_USERNAME", raising=False)
        with pytest.raises(HubError, match="GAMEREC_HUB_REPO"):
            hub.push_artifact("01_prep")

    def test_missing_token_names_the_token(self, artifact, monkeypatch, no_cached_login):
        monkeypatch.setenv("GAMEREC_HUB_REPO", "someone/repo")
        with pytest.raises(HubError, match="HF_TOKEN"):
            hub.push_artifact("01_prep")

    def test_the_token_error_offers_all_three_machines_paths(
        self, artifact, monkeypatch, no_cached_login
    ):
        """Kaggle uses a secret; a laptop uses the CLI login. Both are named."""
        monkeypatch.setenv("GAMEREC_HUB_REPO", "someone/repo")
        with pytest.raises(HubError, match="huggingface-cli login"):
            hub.push_artifact("01_prep")

    def test_a_cached_cli_login_is_accepted_instead_of_the_env_var(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr("huggingface_hub.get_token", lambda: "cached-token")
        assert hub._token() == "cached-token"

    def test_the_env_var_wins_over_a_cached_login(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "from-env")
        monkeypatch.setattr("huggingface_hub.get_token", lambda: "cached-token")
        assert hub._token() == "from-env"

    def test_username_alone_builds_the_default_repo_id(self, monkeypatch):
        monkeypatch.delenv("GAMEREC_HUB_REPO", raising=False)
        monkeypatch.setenv("HF_USERNAME", "someone")
        assert hub._repo_id() == "someone/gamerec-artifacts"

    def test_an_explicit_repo_overrides_the_username(self, monkeypatch):
        monkeypatch.setenv("GAMEREC_HUB_REPO", "org/other-repo")
        monkeypatch.setenv("HF_USERNAME", "someone")
        assert hub._repo_id() == "org/other-repo"


class TestRemotePath:
    def test_a_stage_is_addressed_by_dataset_then_stage(self):
        assert hub.remote_path("01_prep", "steam") == "steam/01_prep"

    def test_two_datasets_do_not_collide(self):
        assert hub.remote_path("01_prep", "amazon") != hub.remote_path("01_prep", "steam")
