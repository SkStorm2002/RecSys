"""Move artifacts between machines via a private Hugging Face Hub repo.

Training runs on Kaggle, where `/kaggle/working` is wiped at session end.
Inference and demos run on the laptop. Prep and evaluation run on the Mac. The
Hub is the one place all three can reach.

`huggingface_hub` is imported lazily inside the functions, so this module
imports cleanly without the `[ml]` extras and without a token — CI can import
it, and it fails only when someone actually tries to transfer something.
"""

from __future__ import annotations

import os
from pathlib import Path

from gamerec.core.env import paths

DEFAULT_REPO = "gamerec-artifacts"


class HubError(RuntimeError):
    """A transfer could not be attempted or did not succeed."""


def _repo_id() -> str:
    """`user/repo` for the artifact store.

    From `GAMEREC_HUB_REPO`, or built from `HF_USERNAME` and the default name.
    """
    if explicit := os.environ.get("GAMEREC_HUB_REPO"):
        return explicit
    user = os.environ.get("HF_USERNAME")
    if not user:
        raise HubError(
            "set GAMEREC_HUB_REPO (as 'user/repo') or HF_USERNAME to locate the artifact store"
        )
    return f"{user}/{DEFAULT_REPO}"


def _token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise HubError(
            "HF_TOKEN is not set. Export it locally, or add it as a Kaggle secret "
            "and load it with UserSecretsClient before calling this."
        )
    return token


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise HubError("huggingface_hub is not installed — pip install -e '.[ml]'") from exc
    return HfApi(token=_token())


def push_artifact(stage: str, dataset: str = "steam") -> str:
    """Upload one stage's artifact directory. Returns the remote path.

    On Kaggle, call this **before** the session ends — `/kaggle/working` does
    not survive it.

    Config is validated before the client is built, so a missing env var is
    reported as a missing env var rather than as an import or network error.
    A failed transfer at the end of a 12-hour session is the worst possible
    moment to be guessing at the cause.
    """
    local = paths().stage(stage, dataset)
    if not local.is_dir():
        raise HubError(f"nothing to push: {local} does not exist")

    repo_id, remote = _repo_id(), f"{dataset}/{stage}"
    _api().upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"artifacts: {remote}",
    )
    return remote


def pull_artifact(stage: str, dataset: str = "steam") -> Path:
    """Download one stage's artifact directory. Returns the local path."""
    repo_id, token = _repo_id(), _token()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise HubError("huggingface_hub is not installed — pip install -e '.[ml]'") from exc

    local = paths().stage(stage, dataset)
    local.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=f"{dataset}/{stage}/*",
        local_dir=str(local.parents[1]),
        token=token,
    )
    return local
