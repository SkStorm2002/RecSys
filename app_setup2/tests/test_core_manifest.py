"""Provenance stamping and stale-artifact detection.

The failure this guards against is not a crash — it is silently training on
last week's embeddings after a machine switch and never finding out.
"""

from __future__ import annotations

import json

import pytest

from gamerec.core import manifest

pytestmark = pytest.mark.smoke


def test_roundtrip_preserves_fields(tmp_path):
    (tmp_path / "out.txt").write_text("data")
    written = manifest.Manifest(stage="01_prep", config_hash="sha1:abc", seed=42)
    written.write(tmp_path)

    read_back = manifest.read(tmp_path)
    assert read_back.stage == "01_prep"
    assert read_back.config_hash == "sha1:abc"
    assert read_back.seed == 42


def test_write_hashes_the_outputs(tmp_path):
    (tmp_path / "a.txt").write_text("alpha")
    (tmp_path / "b.txt").write_text("beta")
    manifest.Manifest(stage="s", config_hash="h", seed=1).write(tmp_path)

    outputs = manifest.read(tmp_path).outputs
    assert set(outputs) == {"a.txt", "b.txt"}
    assert outputs["a.txt"].startswith("sha1:")
    assert outputs["a.txt"] != outputs["b.txt"]


def test_manifest_does_not_hash_itself(tmp_path):
    """Including it would make a stage's hash depend on its own output."""
    (tmp_path / "a.txt").write_text("alpha")
    manifest.Manifest(stage="s", config_hash="h", seed=1).write(tmp_path)
    assert manifest.MANIFEST_NAME not in manifest.read(tmp_path).outputs


def test_read_missing_manifest_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="pull_artifact"):
        manifest.read(tmp_path)


def test_write_creates_the_directory(tmp_path):
    target = tmp_path / "new" / "nested"
    manifest.Manifest(stage="s", config_hash="h", seed=1).write(target)
    assert (target / manifest.MANIFEST_NAME).is_file()


class TestDirHash:
    def test_content_change_changes_the_hash(self, tmp_path):
        d = tmp_path / "d"
        d.mkdir()
        (d / "f.txt").write_text("one")
        before = manifest.dir_hash(d)
        (d / "f.txt").write_text("two")
        assert manifest.dir_hash(d) != before

    def test_rename_changes_the_hash(self, tmp_path):
        """Names are hashed too — same bytes under a new name is a new artifact."""
        d = tmp_path / "d"
        d.mkdir()
        (d / "a.txt").write_text("same")
        before = manifest.dir_hash(d)
        (d / "a.txt").rename(d / "b.txt")
        assert manifest.dir_hash(d) != before

    def test_ignores_the_manifest_file(self, tmp_path):
        d = tmp_path / "d"
        d.mkdir()
        (d / "f.txt").write_text("payload")
        before = manifest.dir_hash(d)
        (d / manifest.MANIFEST_NAME).write_text(json.dumps({"stage": "x"}))
        assert manifest.dir_hash(d) == before


class TestCheckInputs:
    def test_matching_hashes_pass(self):
        manifest.check_inputs({"02_embed": "sha1:aaa"}, {"02_embed": "sha1:aaa"})

    def test_drift_raises_naming_the_stage(self):
        with pytest.raises(manifest.StaleArtifactError, match="02_embed"):
            manifest.check_inputs({"02_embed": "sha1:aaa"}, {"02_embed": "sha1:bbb"})

    def test_a_new_input_is_not_staleness(self):
        """Only shared keys are compared — an added input has nothing to drift from."""
        manifest.check_inputs({"02_embed": "sha1:aaa"}, {"02_embed": "sha1:aaa", "new": "sha1:c"})


def test_start_stamps_machine_and_time():
    opened = manifest.start("05_sidllm", "sha1:abc", seed=7)
    assert opened.stage == "05_sidllm"
    assert opened.machine
    assert opened.started_at.endswith("+00:00")


def test_finish_records_a_non_negative_wall_time(tmp_path):
    opened = manifest.start("s", "sha1:abc", seed=1)
    manifest.finish(opened, tmp_path)
    assert manifest.read(tmp_path).wall_seconds >= 0


def test_git_state_never_raises():
    """Outside a repo it must degrade, not crash — and unknown counts as dirty."""
    sha, dirty = manifest.git_state()
    assert isinstance(sha, str) and sha
    if sha == "unknown":
        assert dirty is True
