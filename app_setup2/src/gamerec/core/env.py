"""Where am I running, and where do the files live?

This module exists because the project runs on three machines — Kaggle for
training, an NVIDIA laptop for inference and demos, an M2 Mac for prep and
evaluation — and each puts data and outputs somewhere different.

**No path is hardcoded anywhere else in the codebase.** Every stage asks this
module. That is what makes the repo clone-and-run on all three.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Machine(StrEnum):
    """Where the process is running."""

    KAGGLE = "kaggle"
    COLAB = "colab"
    LOCAL = "local"


def detect() -> Machine:
    """Identify the host from environment markers.

    Kaggle and Colab are detected by their injected env vars; anything else is
    LOCAL. We deliberately do not try to tell the Mac apart from the NVIDIA
    laptop — nothing in the codebase should branch on that. Code that needs to
    know about compute asks torch for a device, not this function.
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle").is_dir():
        return Machine.KAGGLE
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return Machine.COLAB
    return Machine.LOCAL


def repo_root() -> Path:
    """The repo root, found by walking up from this file.

    Resolved relative to this module rather than to `os.getcwd()`, so a script
    invoked from anywhere — or from a Kaggle notebook — still finds the same
    tree.
    """
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Paths:
    """Resolved roots for one host.

    `data` is read-mostly (the raw corpus); `artifacts` is where stages write.
    On Kaggle these are the mounted input and the writable working dir, which
    are different filesystems — hence two fields rather than one root.
    """

    machine: Machine
    data: Path
    artifacts: Path

    def stage(self, name: str, dataset: str = "steam") -> Path:
        """Artifact directory for one stage, e.g. `stage("03_rqvae")`.

        Does not create it — `manifest.write()` does that when a stage actually
        produces something, so a failed run leaves no empty directory behind to
        be mistaken for a completed one.
        """
        return self.artifacts / dataset / name


def paths() -> Paths:
    """Resolve data and artifact roots for the current host.

    `GAMEREC_DATA` and `GAMEREC_ARTIFACTS` override the defaults, which is how
    you point a run at a scratch disk without editing anything.
    """
    machine = detect()

    if machine is Machine.KAGGLE:
        # /kaggle/input is read-only and /kaggle/working is wiped at session
        # end — which is precisely why core/hub.py exists.
        default_data = Path("/kaggle/input")
        default_artifacts = Path("/kaggle/working/artifacts")
    elif machine is Machine.COLAB:
        default_data = Path("/content/data")
        default_artifacts = Path("/content/artifacts")
    else:
        root = repo_root()
        default_data = root / "data"
        default_artifacts = root / "artifacts"

    return Paths(
        machine=machine,
        data=Path(os.environ.get("GAMEREC_DATA", default_data)),
        artifacts=Path(os.environ.get("GAMEREC_ARTIFACTS", default_artifacts)),
    )
