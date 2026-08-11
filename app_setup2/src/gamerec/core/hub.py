"""Move artifacts between machines via a private Hugging Face Hub repo.

Training runs on Kaggle, where `/kaggle/working` is wiped at session end.
Inference and demos run on the laptop. Prep and evaluation run on the Mac. The
Hub is the one place all three can reach.

**Every transfer is verified against the manifest.** That is the whole point of
this module rather than `scp`. The failure mode when work moves between three
machines is not a crash — it is a truncated `sequences.parquet` that pandas
loads happily, or last week's embeddings silently used for this week's training.
A `sha1` per output file turns both into an error.

`huggingface_hub` is imported lazily inside functions, so this module imports
cleanly without credentials — CI can import it and fails only on a real call.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from gamerec.core import manifest
from gamerec.core.env import paths

DEFAULT_REPO = "gamerec-artifacts"


class HubError(RuntimeError):
    """A transfer could not be attempted, or did not survive verification."""


# ---------------------------------------------------------------------------
# Credentials and addressing
# ---------------------------------------------------------------------------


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
    """A write token, from the environment or from a cached CLI login.

    Two paths because the three machines differ: on Kaggle you load a secret
    into `HF_TOKEN`, while on a laptop `huggingface-cli login` is the normal
    thing to do and caches a token where the library can find it.
    """
    if token := os.environ.get("HF_TOKEN"):
        return token

    try:
        from huggingface_hub import get_token

        cached = get_token()
    except ImportError:
        cached = None

    if cached:
        return cached
    raise HubError(
        "no Hugging Face credentials. Set HF_TOKEN, or run `huggingface-cli login`, "
        "or on Kaggle add HF_TOKEN as a secret and load it into the environment."
    )


def _api():
    # Token first, then the import. A missing token is a config error the
    # caller can fix in one line; reporting it as "huggingface_hub is not
    # installed" sends them to install a package they already have.
    token = _token()
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise HubError("huggingface_hub is not installed — pip install -e '.'") from exc
    return HfApi(token=token)


def remote_path(stage: str, dataset: str = "steam") -> str:
    """Where a stage lives inside the repo."""
    return f"{dataset}/{stage}"


# ---------------------------------------------------------------------------
# Verification — the reason this module exists
# ---------------------------------------------------------------------------


def verify_artifact(stage: str, dataset: str = "steam", directory: Path | None = None) -> list[str]:
    """Re-hash a local artifact against its manifest. Returns a list of problems.

    Empty list means the directory is exactly what the stage wrote. Purely
    local and needs no network, so it is also the cheapest way to answer "did
    I edit something by hand and forget".

    Checks three distinct failures:

    - a file recorded in the manifest is **missing** (partial download)
    - a file's content **differs** from its recorded hash (truncation, corruption)
    - a file exists that the manifest does **not** record (something added by
      hand, which will not survive a round-trip and should not be trusted)
    """
    local = directory or paths().stage(stage, dataset)
    problems: list[str] = []

    if not local.is_dir():
        return [f"{local} does not exist"]

    try:
        stamp = manifest.read(local)
    except FileNotFoundError:
        return [f"{local} has no {manifest.MANIFEST_NAME} — it was not written by a stage"]

    on_disk = {p.name for p in local.iterdir() if p.is_file() and p.name != manifest.MANIFEST_NAME}

    for name, expected in stamp.outputs.items():
        path = local / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif manifest.file_hash(path) != expected:
            problems.append(f"corrupt: {name} (hash differs from the manifest)")

    for extra in sorted(on_disk - set(stamp.outputs)):
        problems.append(f"unrecorded: {extra} (not in the manifest; will not round-trip)")

    return problems


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


def push_artifact(stage: str, dataset: str = "steam", *, verify: bool = True) -> str:
    """Upload one stage's artifact directory. Returns the remote path.

    On Kaggle, call this **before** the session ends — `/kaggle/working` does
    not survive it.

    Verifies locally first. Pushing an artifact whose files no longer match its
    own manifest would publish a lie: every consumer checks input hashes
    against that manifest, so the corruption would be invisible until a metric
    came out wrong.
    """
    local = paths().stage(stage, dataset)
    if not local.is_dir():
        raise HubError(f"nothing to push: {local} does not exist")

    if verify:
        problems = verify_artifact(stage, dataset)
        if problems:
            raise HubError(
                f"refusing to push {stage} — local artifact does not match its manifest:\n  "
                + "\n  ".join(problems)
                + "\nRe-run the stage, or pass verify=False if you know why."
            )

    repo_id, remote = _repo_id(), remote_path(stage, dataset)
    _api().upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"artifacts: {remote}",
    )
    return remote


def pull_artifact(stage: str, dataset: str = "steam", *, verify: bool = True) -> Path:
    """Download one stage's artifact directory. Returns the local path.

    Verifies after downloading and **deletes the directory if verification
    fails**, rather than leaving a half-written artifact that looks complete.
    A truncated parquet loads without complaint; the next stage would train on
    it and only the metrics would be wrong.
    """
    repo_id, token = _repo_id(), _token()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise HubError("huggingface_hub is not installed — pip install -e '.'") from exc

    local = paths().stage(stage, dataset)
    # Create the *parent*, not the stage directory: a failed download must not
    # leave an empty directory behind to be mistaken for a completed stage.
    local.parents[1].mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=f"{remote_path(stage, dataset)}/*",
        local_dir=str(local.parents[1]),
        token=token,
    )

    if not local.is_dir():
        raise HubError(
            f"{remote_path(stage, dataset)} is not in {repo_id} — nothing was downloaded. "
            f"Run `python scripts/sync.py list` to see what is there."
        )

    if verify:
        problems = verify_artifact(stage, dataset)
        if problems:
            shutil.rmtree(local, ignore_errors=True)
            raise HubError(
                f"pulled {stage} but it failed verification, so it was deleted:\n  "
                + "\n  ".join(problems)
                + "\nRetry the pull; if it persists the remote copy is bad."
            )
    return local


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------


def list_remote(dataset: str = "steam") -> list[str]:
    """Stage names present in the repo for one dataset, sorted."""
    # Resolved before the try, deliberately. Calling _repo_id() to build the
    # error message would raise a *second* time when the repo is the thing
    # misconfigured — replacing a clear config error with a confusing one
    # about connectivity.
    repo_id = _repo_id()
    api = _api()
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    except Exception as exc:
        raise HubError(f"could not list {repo_id}: {exc}") from exc

    prefix = f"{dataset}/"
    stages = {f.split("/")[1] for f in files if f.startswith(prefix) and f.count("/") >= 2}
    return sorted(stages)


def remote_manifest(stage: str, dataset: str = "steam") -> manifest.Manifest | None:
    """The remote stage's manifest, or None if that stage is not there.

    Downloads one small JSON, not the artifact — this is what makes `status`
    cheap enough to run before every push.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise HubError("huggingface_hub is not installed — pip install -e '.'") from exc

    try:
        path = hf_hub_download(
            repo_id=_repo_id(),
            repo_type="dataset",
            filename=f"{remote_path(stage, dataset)}/{manifest.MANIFEST_NAME}",
            token=_token(),
        )
    except Exception:
        return None
    return manifest.read(Path(path).parent)
