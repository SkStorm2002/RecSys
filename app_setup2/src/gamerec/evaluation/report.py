"""Scoring lanes, comparing them, and writing the stage-06 artifact.

Three outputs, each for a different reader:

- **`per_user.parquet`** — one row per (user, split, lane). The raw material.
  Keeping it means a significance test can be re-run, or a new comparison
  added, without re-scoring anything.
- **`results.json`** — aggregate metrics with confidence intervals. Nested two
  levels so `pd.json_normalize` flattens it to `loo.popularity.ndcg@10.mean`,
  which makes comparing runs a glob rather than a parser.
- **`report.md`** — the table a human reads.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gamerec.evaluation import metrics, stats
from gamerec.evaluation.protocols import EvalTask, rank_from_scores

# Ranked predictions, best first, padded with metrics.PAD. A lane is a plain
# callable, not a Protocol — there is one real implementation per lane and no
# reason to freeze an interface before the second one exists.
Lane = Callable[[EvalTask, int], np.ndarray]


def rank_by_score(
    task: EvalTask,
    score_fn: Callable[[EvalTask, int], np.ndarray],
    k: int,
) -> np.ndarray:
    """Turn a full-catalog scorer into ranked predictions.

    For lanes that score every item — popularity, SASRec, dense retrieval.
    Generative lanes produce a ranked list directly and skip this.

    Seen items are masked here, in one place, so no lane can forget to and
    quietly bank its top-K on games the user already owns.
    """
    predictions = np.empty((task.n_users, k), dtype=np.int64)
    for row in range(task.n_users):
        scores = np.asarray(score_fn(task, row), dtype="float64").copy()
        task.mask_seen(scores, row)
        predictions[row] = rank_from_scores(scores, k)
    return predictions


def score_lane(
    task: EvalTask,
    predictions: np.ndarray,
    *,
    lane: str,
    k_values: tuple[int, ...] = (5, 10, 20),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-user scores and the aggregate summary for one lane on one split."""
    hits = metrics.hits_matrix(predictions, task.target_users, task.target_items, task.n_items)
    n_targets = metrics.n_targets_per_user(task.target_users, task.n_users)

    per_user: dict[str, np.ndarray] = {
        "user_id": task.user_ids,
        "n_targets": n_targets,
    }
    for k in k_values:
        per_user[f"recall@{k}"] = metrics.recall_at_k(hits, n_targets, k)
        per_user[f"ndcg@{k}"] = metrics.ndcg_at_k(hits, n_targets, k)
        per_user[f"mrr@{k}"] = metrics.mrr_at_k(hits, k)

    frame = pd.DataFrame(per_user)
    frame.insert(0, "lane", lane)
    frame.insert(0, "split", task.split)

    summary: dict[str, Any] = {}
    for column in frame.columns:
        if "@" in column:
            summary[column] = stats.bootstrap_ci(frame[column].to_numpy()).as_dict()

    # Beyond-accuracy: reported alongside accuracy, never instead of it. A lane
    # that only surfaces hits is not doing the job here, whatever its NDCG.
    headline = max(k_values) if 10 not in k_values else 10
    summary["coverage"] = metrics.coverage(predictions, task.n_items, headline)
    summary["rec_gini"] = metrics.recommendation_gini(predictions, task.n_items, headline)
    summary["mean_pop_rank"] = metrics.mean_popularity_rank(
        predictions, task.item_popularity, headline
    )
    summary["n_users"] = task.n_users
    summary["n_targets"] = int(n_targets.sum())
    return frame, summary


def compare_lanes(
    per_user: pd.DataFrame,
    *,
    split: str,
    baseline: str,
    metric: str = "ndcg@10",
) -> list[stats.Comparison]:
    """Every lane against `baseline`, paired on user, for one metric.

    Pairing is by `user_id` via an inner join rather than by row order. Two
    lanes evaluated on the same split *should* have identical user sets, but
    "should" is not a guarantee worth resting a p-value on.
    """
    frame = per_user[per_user["split"] == split]
    if baseline not in set(frame["lane"]):
        return []

    base = frame[frame["lane"] == baseline][["user_id", metric]]
    out: list[stats.Comparison] = []
    for lane in frame["lane"].unique():
        if lane == baseline:
            continue
        other = frame[frame["lane"] == lane][["user_id", metric]]
        merged = base.merge(other, on="user_id", suffixes=("_base", "_lane"))
        out.append(
            stats.compare(
                merged[f"{metric}_lane"].to_numpy(),
                merged[f"{metric}_base"].to_numpy(),
                metric=metric,
                lane_a=lane,
                lane_b=baseline,
                split=split,
            )
        )
    return out


def write_report(
    per_user: pd.DataFrame,
    results: dict[str, Any],
    comparisons: list[stats.Comparison],
    out_dir: Path,
    *,
    notes: str = "",
) -> None:
    """Write the three artifacts, flat, into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_user.to_parquet(out_dir / "per_user.parquet", compression="zstd", index=False)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    (out_dir / "report.md").write_text(_render(results, comparisons, notes))


def _render(
    results: dict[str, Any],
    comparisons: list[stats.Comparison],
    notes: str,
) -> str:
    lines = [
        "# Evaluation report",
        "",
        "*Generated by `scripts/evaluate.py`. Full catalog, no sampled negatives.*",
        "",
        "Every cell is `mean [95% bootstrap CI]` over per-user scores.",
        "",
    ]

    for split, lanes in results.items():
        if not isinstance(lanes, dict):
            continue
        lines += [f"## Split · {split}", ""]
        lines += [
            "| lane | Recall@10 | NDCG@10 | MRR@10 | Recall@20 | coverage | rec-Gini | pop-rank |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for lane, summary in lanes.items():
            lines.append(
                f"| {lane} "
                f"| {_cell(summary, 'recall@10')} "
                f"| {_cell(summary, 'ndcg@10')} "
                f"| {_cell(summary, 'mrr@10')} "
                f"| {_cell(summary, 'recall@20')} "
                f"| {summary.get('coverage', 0):.3f} "
                f"| {summary.get('rec_gini', 0):.3f} "
                f"| {summary.get('mean_pop_rank', 0):.3f} |"
            )
        first = next(iter(lanes.values()), {})
        lines += [
            "",
            f"{first.get('n_users', 0):,} users · {first.get('n_targets', 0):,} targets.",
            "",
        ]

    if comparisons:
        lines += [
            "## Paired comparisons",
            "",
            "A win needs **p < 0.05 and a CI excluding zero**. At this sample size the CI is "
            "the informative output — a 0.001 difference clears p < 0.05 and means nothing.",
            "",
            "| split | metric | lane | vs | diff | 95% CI | p | ties | significant |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in comparisons:
            lines.append(
                f"| {c.split} | {c.metric} | {c.lane_a} | {c.lane_b} | {c.diff:+.4f} "
                f"| [{c.diff_ci_low:+.4f}, {c.diff_ci_high:+.4f}] "
                f"| {c.p_value:.2e} | {c.n_ties:,} "
                f"| {'**yes**' if c.significant else 'no'} |"
            )
        lines.append("")

    if notes:
        lines += ["## Notes", "", notes, ""]
    return "\n".join(lines)


def _cell(summary: dict[str, Any], key: str) -> str:
    value = summary.get(key)
    if not isinstance(value, dict):
        return "—"
    return f"{value['mean']:.4f} [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"
