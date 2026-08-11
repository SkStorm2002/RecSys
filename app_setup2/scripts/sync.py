"""Move artifacts between this machine and the Hugging Face Hub.

    python scripts/sync.py status              what is here vs what is there
    python scripts/sync.py push 01_prep        upload one stage
    python scripts/sync.py pull --all          download everything
    python scripts/sync.py verify --all        re-hash local files, no network

Three machines share this project — Kaggle trains, the laptop serves, the Mac
preps and evaluates — and `/kaggle/working` is wiped at session end. This is how
work survives a session switch.

**Run `status` before `push`.** It is one small JSON download per stage and it
is the only thing standing between you and overwriting a Kaggle training run
with a stale local copy.

Argument parsing only. The work is in `gamerec.core.hub`.
"""

from __future__ import annotations

import argparse
import sys

from gamerec.core import config, hub, manifest
from gamerec.core.env import paths

# Numbering follows data dependency — see log_docs/01_ARCHITECTURE.md §3.
STAGES = ["01_prep", "02_embed", "03_rqvae", "04_sasrec", "05_sidllm", "06_eval"]

OK, WARN, BAD = "ok", "!!", "XX"


def local_stages(dataset: str) -> list[str]:
    """Stages that exist on this machine, in pipeline order."""
    root = paths().artifacts / dataset
    if not root.is_dir():
        return []
    present = {p.name for p in root.iterdir() if p.is_dir()}
    known = [s for s in STAGES if s in present]
    return known + sorted(present - set(known))


def resolve(args, dataset: str) -> list[str]:
    """Which stages the command applies to."""
    if args.all:
        return local_stages(dataset) if args.command in ("push", "verify") else STAGES
    if not args.stages:
        raise SystemExit("name at least one stage, or pass --all")
    unknown = [s for s in args.stages if s not in STAGES]
    if unknown:
        print(f"note: {', '.join(unknown)} is not a known stage name", file=sys.stderr)
    return args.stages


def short(stamp: manifest.Manifest | None) -> str:
    """One-line description of a manifest, for the status table."""
    if stamp is None:
        return "—"
    dirty = "*" if stamp.git_dirty else ""
    return (
        f"{stamp.config_hash[5:13]} {stamp.git_sha}{dirty} {stamp.started_at[:10]} {stamp.machine}"
    )


def cmd_status(args, dataset: str) -> int:
    """Compare local and remote, stage by stage. One JSON download each."""
    here = set(local_stages(dataset))
    try:
        there = set(hub.list_remote(dataset))
    except hub.HubError as exc:
        # No "could not reach the hub" wrapper — the vast majority of these are
        # a missing env var, and blaming the network sends you debugging the
        # wrong thing.
        print(f"{exc}", file=sys.stderr)
        return 1

    rows, exit_code = [], 0
    for stage in [s for s in STAGES if s in here | there] + sorted((here | there) - set(STAGES)):
        loc = manifest.read(paths().stage(stage, dataset)) if stage in here else None
        rem = hub.remote_manifest(stage, dataset) if stage in there else None

        if loc and rem:
            same = loc.config_hash == rem.config_hash and loc.outputs == rem.outputs
            flag = OK if same else WARN
            note = "" if same else "differ — check before pushing"
        elif loc:
            flag, note = WARN, "local only — not pushed"
        else:
            flag, note = WARN, "remote only — not pulled"

        problems = hub.verify_artifact(stage, dataset) if stage in here else []
        if problems:
            flag, note, exit_code = BAD, f"LOCAL CORRUPT: {problems[0]}", 1

        rows.append((flag, stage, short(loc), short(rem), note))

    if not rows:
        print("no artifacts locally or on the hub")
        return 0

    print(f"\n  {'':3}{'stage':<10} {'local':<34} {'remote':<34} note")
    print(f"  {'-' * 3}{'-' * 10} {'-' * 34} {'-' * 34} {'-' * 30}")
    for flag, stage, loc, rem, note in rows:
        print(f"  {flag:<3}{stage:<10} {loc:<34} {rem:<34} {note}")
    print("\n  columns: config-hash git-sha(*=dirty) date machine\n")
    return exit_code


def cmd_verify(args, dataset: str) -> int:
    """Re-hash local files against their manifests. No network."""
    exit_code = 0
    for stage in resolve(args, dataset):
        problems = hub.verify_artifact(stage, dataset)
        if problems:
            exit_code = 1
            print(f"  {BAD} {stage}")
            for p in problems:
                print(f"       {p}")
        else:
            print(f"  {OK} {stage}")
    return exit_code


def cmd_push(args, dataset: str) -> int:
    """Upload. Verifies locally first and refuses on mismatch."""
    exit_code = 0
    for stage in resolve(args, dataset):
        if args.dry_run:
            print(f"  would push {stage} -> {hub.remote_path(stage, dataset)}")
            continue
        try:
            print(f"  pushing {stage} ...", flush=True)
            print(
                f"  {OK} {stage} -> {hub.push_artifact(stage, dataset, verify=not args.no_verify)}"
            )
        except hub.HubError as exc:
            exit_code = 1
            print(f"  {BAD} {stage}: {exc}", file=sys.stderr)
    return exit_code


def cmd_pull(args, dataset: str) -> int:
    """Download. Verifies after, and deletes the directory if it fails."""
    exit_code = 0
    for stage in resolve(args, dataset):
        target = paths().stage(stage, dataset)
        if target.is_dir() and not args.force:
            print(f"  {OK} {stage} already here (pass --force to overwrite)")
            continue
        if args.dry_run:
            print(f"  would pull {hub.remote_path(stage, dataset)} -> {target}")
            continue
        try:
            print(f"  pulling {stage} ...", flush=True)
            print(
                f"  {OK} {stage} <- {hub.pull_artifact(stage, dataset, verify=not args.no_verify)}"
            )
        except hub.HubError as exc:
            exit_code = 1
            print(f"  {BAD} {stage}: {exc}", file=sys.stderr)
    return exit_code


def cmd_list(args, dataset: str) -> int:
    """What is on the hub."""
    try:
        stages = hub.list_remote(dataset)
    except hub.HubError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    print(f"\n  {hub._repo_id()} · {dataset}")
    for stage in stages or []:
        print(f"    {stage}")
    if not stages:
        print("    (empty)")
    print()
    return 0


COMMANDS = {
    "status": cmd_status,
    "push": cmd_push,
    "pull": cmd_pull,
    "verify": cmd_verify,
    "list": cmd_list,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("stages", nargs="*", help=f"any of: {', '.join(STAGES)}")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--config", default="configs/steam.yaml")
    parser.add_argument("--dataset", default=None, help="default: dataset from the config")
    parser.add_argument("--force", action="store_true", help="pull over an existing directory")
    parser.add_argument("--dry-run", action="store_true", help="say what would move")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip hash checking — only when you know why",
    )
    args = parser.parse_args()

    dataset = args.dataset or config.require(config.load(args.config), "dataset")
    raise SystemExit(COMMANDS[args.command](args, dataset))


if __name__ == "__main__":
    main()
