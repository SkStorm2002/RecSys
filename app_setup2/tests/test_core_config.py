"""Config loading and hashing.

The hash is what ties a number in a results table to the settings that produced
it, so its stability is worth testing rather than assuming.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from gamerec.core import config

pytestmark = pytest.mark.smoke


@pytest.fixture
def cfg_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("a: 1\nb:\n  c: [1, 2]\n  d: hello\n")
    return path


def test_load_returns_nested_values(cfg_file):
    cfg = config.load(cfg_file)
    assert cfg["a"] == 1
    assert cfg["b"]["d"] == "hello"
    assert cfg["b"]["c"] == (1, 2)


def test_loaded_config_is_immutable(cfg_file):
    """A config that can be mutated after loading is one whose hash lies."""
    cfg = config.load(cfg_file)
    with pytest.raises(TypeError):
        cfg["a"] = 2
    with pytest.raises(TypeError):
        cfg["b"]["d"] = "changed"


def test_missing_file_names_the_path(tmp_path):
    with pytest.raises(config.ConfigError, match=r"nope\.yaml"):
        config.load(tmp_path / "nope.yaml")


def test_non_mapping_config_is_rejected(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    with pytest.raises(config.ConfigError, match="mapping"):
        config.load(path)


def test_hash_ignores_key_order(tmp_path):
    one = tmp_path / "one.yaml"
    two = tmp_path / "two.yaml"
    one.write_text("a: 1\nb: 2\n")
    two.write_text("b: 2\na: 1\n")
    assert config.config_hash(config.load(one)) == config.config_hash(config.load(two))


def test_hash_changes_with_a_nested_value(tmp_path):
    one = tmp_path / "one.yaml"
    two = tmp_path / "two.yaml"
    one.write_text("m:\n  lr: 0.001\n")
    two.write_text("m:\n  lr: 0.002\n")
    assert config.config_hash(config.load(one)) != config.config_hash(config.load(two))


def test_hash_is_stable_across_processes(cfg_file):
    """The trap this guards: Python's built-in hash() is salted per process.

    Using it would give a different config hash on every run, silently
    destroying the link between a manifest and the settings behind it.
    """
    in_process = config.config_hash(config.load(cfg_file))

    script = textwrap.dedent(f"""
        from gamerec.core import config
        print(config.config_hash(config.load({str(cfg_file)!r})))
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": "1", "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == in_process


def test_require_reports_the_full_path(cfg_file):
    """`KeyError: 'size'` tells you nothing about which section was wrong."""
    cfg = config.load(cfg_file)
    assert config.require(cfg, "b.d") == "hello"
    with pytest.raises(config.ConfigError, match=r"b\.missing"):
        config.require(cfg, "b.missing")


def test_to_dict_is_mutable_and_json_ready(cfg_file):
    plain = config.to_dict(config.load(cfg_file))
    plain["a"] = 99  # must not raise — manifests need a mutable copy
    assert plain["b"]["c"] == [1, 2]
