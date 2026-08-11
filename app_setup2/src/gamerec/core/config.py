"""YAML in, frozen mapping out, plus a stable hash of it.

Deliberately not Hydra. Hydra's payoff is multirun sweeps and composed config
groups; the only sweep in scope is the RQ-VAE grid, which is a loop. Its
per-run timestamped output directory also fights our artifact layout, which is
keyed by *stage* so stages can be re-run independently and cached by input
hash. See log_docs/DECISIONS.md for the trigger that would reverse this.

The load-bearing part is `config_hash`: two runs with the same hash used the
same settings, so a differing number is explained by a differing hash rather
than by memory.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml


class ConfigError(ValueError):
    """A config file is missing, malformed, or missing a required key."""


def _freeze(value: Any) -> Any:
    """Recursively make a parsed YAML tree immutable.

    A config that can be mutated after loading is a config whose hash lies.
    """
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    """Inverse of `_freeze`, for serialisation."""
    if isinstance(value, (MappingProxyType, dict)):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


def load(path: str | Path) -> Mapping[str, Any]:
    """Load a YAML config into a frozen mapping."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")

    parsed = yaml.safe_load(path.read_text()) or {}
    if not isinstance(parsed, dict):
        raise ConfigError(f"config must be a mapping at the top level: {path}")

    return _freeze(parsed)


def config_hash(cfg: Mapping[str, Any]) -> str:
    """A stable `sha1:` hash of a config.

    Stable across processes and machines because it hashes canonical JSON with
    sorted keys — not `repr`, and not Python's `hash()`, which is salted per
    process and would silently produce a different answer every run.
    """
    canonical = json.dumps(_thaw(cfg), sort_keys=True, separators=(",", ":"))
    return "sha1:" + hashlib.sha1(canonical.encode()).hexdigest()


def to_dict(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """A plain, mutable, JSON-serialisable copy — for writing into a manifest."""
    return _thaw(cfg)


def require(cfg: Mapping[str, Any], dotted: str) -> Any:
    """Fetch a nested key, e.g. `require(cfg, "rqvae.codebook_size")`.

    Raises with the full path rather than a bare `KeyError` on the last
    fragment, because "KeyError: 'size'" tells you nothing about which of six
    config sections was wrong.
    """
    node: Any = cfg
    walked: list[str] = []
    for part in dotted.split("."):
        walked.append(part)
        if not isinstance(node, (MappingProxyType, dict)) or part not in node:
            raise ConfigError(f"missing config key: {'.'.join(walked)}")
        node = node[part]
    return node
