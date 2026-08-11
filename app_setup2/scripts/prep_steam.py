"""Stage 01 · Steam corpus -> per-user sequences, catalog, splits.

    python scripts/prep_steam.py --config configs/steam.yaml

Argument parsing and provenance only. The work is in `gamerec.data_prep`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gamerec.core import config, hub, manifest
from gamerec.core.env import paths
from gamerec.core.seed import seed_everything
from gamerec.data_prep import steam

STAGE = "01_prep"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/steam.yaml")
    parser.add_argument("--out", default=None, help="override the artifact directory")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--push", action="store_true", help="push to HF Hub on success")
    parser.add_argument("--force", action="store_true", help="rebuild over an existing artifact")
    parser.add_argument(
        "--dry-run",
        type=int,
        default=None,
        metavar="N",
        help="cap the user subsample at N — exercises the whole path in ~90s",
    )
    args = parser.parse_args()

    cfg = config.load(args.config)
    dataset = config.require(cfg, "dataset")
    seed = seed_everything(args.seed if args.seed is not None else config.require(cfg, "seed"))
    out = Path(args.out) if args.out else paths().stage(STAGE, dataset)

    if (out / manifest.MANIFEST_NAME).is_file() and not args.force:
        raise SystemExit(f"{out} already has a manifest — pass --force to rebuild")

    m = manifest.start(STAGE, config.config_hash(cfg), seed, config.to_dict(cfg))
    # Hash the raw files before the compute, so a swapped corpus surfaces at
    # second 8 rather than minute 4. (size, mtime) is not a substitute: mtime
    # changes on a byte-identical re-download and does not change on a
    # same-size in-place edit.
    m.inputs = {name: manifest.file_hash(p) for name, p in steam.raw_inputs(cfg).items()}

    stats = steam.prepare(cfg, out, seed=seed, n_users_override=args.dry_run)
    m.metrics = stats
    manifest.finish(m, out)

    print(f"{STAGE} -> {out}")
    for key in ("final.n_users", "final.n_items", "final.n_interactions", "final.seq_len_mean"):
        print(f"  {key:28s} {stats[key]}")
    print(f"  {'day-zero train rows (loo)':28s} {stats['day_zero.n_train_loo']}")
    print(f"  {'day-zero train rows (temporal)':28s} {stats['day_zero.n_train_temporal']}")

    if args.push:
        print(hub.push_artifact(STAGE, dataset))


if __name__ == "__main__":
    main()
