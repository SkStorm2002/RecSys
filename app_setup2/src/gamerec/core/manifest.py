"""The provenance stamp written beside every artifact.

When work moves between three machines, the failure mode is not a crash — it is
silently training on last week's embeddings and never finding out. So every
stage records the **hashes of the inputs it consumed**, and every stage checks
them before it runs. A stale artifact becomes detectable rather than invisible.

Roughly the highest reproducibility-per-line ratio available.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gamerec.core.env import detect, repo_root

MANIFEST_NAME = "manifest.json"
_HASH_CHUNK = 1 << 20  # 1 MiB — checkpoints are large; don't slurp them


class StaleArtifactError(RuntimeError):
    """An input artifact's hash differs from what a downstream stage recorded."""


def file_hash(path: str | Path) -> str:
    """`sha1:` hash of a file, read in chunks."""
    digest = hashlib.sha1()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            digest.update(chunk)
    return "sha1:" + digest.hexdigest()


def dir_hash(path: str | Path) -> str:
    """`sha1:` hash of a directory's contents.

    Hashes each file's repo-relative name together with its content hash, in
    sorted order, so the result is independent of filesystem iteration order
    and changes if a file is renamed. `manifest.json` itself is excluded —
    including it would make a stage's hash depend on its own output.
    """
    root = Path(path)
    digest = hashlib.sha1()
    for child in sorted(p for p in root.rglob("*") if p.is_file()):
        if child.name == MANIFEST_NAME:
            continue
        digest.update(str(child.relative_to(root)).encode())
        digest.update(file_hash(child).encode())
    return "sha1:" + digest.hexdigest()


def git_state() -> tuple[str, bool]:
    """`(short_sha, dirty)` for the repo, or `("unknown", True)` outside git.

    Unknown counts as dirty: a result you cannot tie to a commit should never
    be presented as reproducible.
    """
    try:
        root = repo_root()
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        return sha, bool(status)
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


@dataclass(slots=True)
class Manifest:
    """What produced one artifact directory."""

    stage: str
    config_hash: str
    seed: int
    git_sha: str = ""
    git_dirty: bool = True
    machine: str = ""
    started_at: str = ""
    wall_seconds: float = 0.0
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def write(self, directory: str | Path) -> Path:
        """Stamp `directory`, hashing its contents as the outputs.

        Creates the directory if needed. Call this *after* the stage has
        written its files — the output hashes are computed here.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)

        self.outputs = {
            p.name: file_hash(p)
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != MANIFEST_NAME
        }

        target = out / MANIFEST_NAME
        target.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")
        return target


def read(directory: str | Path) -> Manifest:
    """Load the manifest from an artifact directory."""
    target = Path(directory) / MANIFEST_NAME
    if not target.is_file():
        raise FileNotFoundError(
            f"no {MANIFEST_NAME} in {directory} — the stage that writes it has not run "
            f"on this machine. Pull it with core.hub.pull_artifact()."
        )
    return Manifest(**json.loads(target.read_text()))


def check_inputs(expected: dict[str, str], actual: dict[str, str]) -> None:
    """Raise if any input artifact has changed since it was recorded.

    `expected` comes from a stored manifest, `actual` from hashing what is on
    disk right now. Only shared keys are compared — a new input appearing is
    not staleness.
    """
    drifted = [k for k in expected.keys() & actual.keys() if expected[k] != actual[k]]
    if drifted:
        raise StaleArtifactError(
            "input artifacts changed since this stage last ran: "
            + ", ".join(sorted(drifted))
            + ". Re-run those stages, or delete this stage's output to rebuild."
        )


def start(
    stage: str, config_hash: str, seed: int, config: dict[str, Any] | None = None
) -> Manifest:
    """Open a manifest at the start of a stage.

    Stamps git state, machine and start time now; `wall_seconds` is filled in
    by `finish()`.
    """
    sha, dirty = git_state()
    manifest = Manifest(
        stage=stage,
        config_hash=config_hash,
        seed=seed,
        git_sha=sha,
        git_dirty=dirty,
        machine=str(detect()),
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config=config or {},
    )
    # Monotonic, so a wall time can't go negative if the system clock steps.
    manifest.wall_seconds = -time.monotonic()
    return manifest


def finish(manifest: Manifest, directory: str | Path) -> Path:
    """Close out a stage: compute wall time and write the stamp."""
    manifest.wall_seconds = round(manifest.wall_seconds + time.monotonic(), 1)
    return manifest.write(directory)
