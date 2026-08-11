"""Stage 06 · full-catalog evaluation for every lane.

    python scripts/evaluate.py --config configs/steam.yaml --lanes oracle,random

Written in phase 1, before any model exists — an evaluation built after the
models is grading your own homework. Until a real lane lands, the only lanes
available are the two instruments in `evaluation/reference.py`, which check the
harness against answers that are arithmetic.

Argument parsing and provenance only. The work is in `gamerec.evaluation`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gamerec.core import config, hub, manifest
from gamerec.core.env import paths
from gamerec.core.seed import seed_everything
from gamerec.evaluation import protocols, reference, report

STAGE = "06_eval"
PREP_STAGE = "01_prep"

# Lanes that need no trained artifact. Real lanes register here as they land.
LANES = {
    "oracle": lambda task, k, seed: reference.oracle_ranking(task, k),
    "random": lambda task, k, seed: reference.random_ranking(task, k, seed=seed),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/steam.yaml")
    parser.add_argument("--lanes", default="random", help="comma-separated: " + ",".join(LANES))
    parser.add_argument("--splits", default=None, help="default: protocol.splits from the config")
    parser.add_argument("--baseline", default=None, help="lane to compare the others against")
    parser.add_argument("--prep", default=None, help="override the 01_prep directory")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="cap users — for a fast check")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = config.load(args.config)
    dataset = config.require(cfg, "dataset")
    seed = seed_everything(args.seed if args.seed is not None else config.require(cfg, "seed"))

    prep = Path(args.prep) if args.prep else paths().stage(PREP_STAGE, dataset)
    out = Path(args.out) if args.out else paths().stage(STAGE, dataset)
    if (out / manifest.MANIFEST_NAME).is_file() and not args.force:
        raise SystemExit(f"{out} already has a manifest — pass --force to rebuild")

    lanes = [name.strip() for name in args.lanes.split(",") if name.strip()]
    unknown = set(lanes) - set(LANES)
    if unknown:
        raise SystemExit(
            f"unknown lane(s): {', '.join(sorted(unknown))}. Known: {', '.join(LANES)}"
        )

    splits = args.splits.split(",") if args.splits else list(config.require(cfg, "protocol.splits"))
    k_values = tuple(config.require(cfg, "eval.k_values"))
    max_seq_len = int(config.require(cfg, "protocol.max_seq_len"))

    if not config.require(cfg, "eval.full_catalog"):
        raise SystemExit(
            "eval.full_catalog is false — sampled negatives are banned in this project"
        )

    m = manifest.start(STAGE, config.config_hash(cfg), seed, config.to_dict(cfg))
    m.inputs = {PREP_STAGE: manifest.dir_hash(prep)}

    frames: list[pd.DataFrame] = []
    results: dict = {}

    for split in splits:
        task = protocols.load_task(prep, split, max_seq_len=max_seq_len)
        if args.limit:
            task = _head(task, args.limit)
        results[split] = {}
        print(f"\n{split}: {task.n_users:,} users · {task.n_targets:,} targets")

        for lane in lanes:
            predictions = LANES[lane](task, max(k_values), seed)
            frame, summary = report.score_lane(task, predictions, lane=lane, k_values=k_values)
            frames.append(frame)
            results[split][lane] = summary
            print(
                f"  {lane:10s} NDCG@10 {summary['ndcg@10']['mean']:.5f}  "
                f"Recall@10 {summary['recall@10']['mean']:.5f}  "
                f"coverage {summary['coverage']:.3f}"
            )

    per_user = pd.concat(frames, ignore_index=True)
    comparisons = []
    if args.baseline:
        for split in splits:
            comparisons += report.compare_lanes(per_user, split=split, baseline=args.baseline)

    report.write_report(per_user, results, comparisons, out, notes=_notes(lanes))
    m.metrics = _flat(results)
    manifest.finish(m, out)
    print(f"\n{STAGE} -> {out}")

    if args.push:
        print(hub.push_artifact(STAGE, dataset))


def _head(task: protocols.EvalTask, n: int) -> protocols.EvalTask:
    """First `n` users, targets kept consistent. For a fast smoke check only."""
    keep = task.target_users < n
    return protocols.EvalTask(
        split=task.split,
        user_ids=task.user_ids[:n],
        histories=task.histories[:n],
        target_users=task.target_users[keep],
        target_items=task.target_items[keep],
        n_items=task.n_items,
        item_popularity=task.item_popularity,
    )


def _flat(results: dict) -> dict:
    """`{split: {lane: {metric: {...}}}}` -> dotted keys, for the manifest."""
    out = {}
    for split, lanes in results.items():
        for lane, summary in lanes.items():
            for metric, value in summary.items():
                if isinstance(value, dict):
                    out[f"{split}.{lane}.{metric}"] = round(value["mean"], 6)
                else:
                    out[f"{split}.{lane}.{metric}"] = value
    return out


def _notes(lanes: list[str]) -> str:
    if not set(lanes) - {"oracle", "random"}:
        return (
            "**Instrument check only — no model has been evaluated here.** `oracle` and "
            "`random` exist to verify the harness against answers that are arithmetic: "
            "oracle must read exactly 1.0000, and random must land near k/N. Neither is a "
            "baseline. The popularity floor is the first real lane and arrives in stage 3."
        )
    return ""


if __name__ == "__main__":
    main()
