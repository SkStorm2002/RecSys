"""Reading the Steam corpus, and running the stage.

The corpus is the Kaggle "Game Recommendations on Steam" dump: four files, of
which `recommendations.csv` is 2.0 GB and 41,154,794 rows. Data prep runs on an
8 GB Mac, so how that file is read is a design constraint rather than a detail
— see `load_interactions`.

Everything corpus-specific lives here. The rules live in `protocol.py` and know
nothing about Steam.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from gamerec.core.config import require
from gamerec.core.env import paths
from gamerec.data_prep import protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

# The five columns of recommendations.csv we keep. `helpful` and `funny` are
# dropped — nothing downstream uses either, and at 41M rows they are not free.
_REVIEW_DTYPES = {
    "app_id": "int32",
    "user_id": "int32",
    "hours": "float32",
    "is_recommended": "bool",
    "review_id": "int64",
}
_REVIEW_COLS = ["app_id", "date", "is_recommended", "hours", "user_id", "review_id"]


class CorpusError(RuntimeError):
    """The raw corpus is missing, or is not the corpus we expect."""


# ---------------------------------------------------------------------------
# Locating the raw files
# ---------------------------------------------------------------------------


def raw_inputs(cfg: Mapping[str, Any]) -> dict[str, Path]:
    """Resolve the four raw files under the data root.

    The **only** function in this module that calls `paths()`. Everything else
    takes a `Path`, which is what makes the rest testable against a directory
    of two-row CSVs.
    """
    root = paths().data / require(cfg, "data.raw_dir")
    files = {
        "users": require(cfg, "data.users_file"),
        "reviews": require(cfg, "data.reviews_file"),
        "games": require(cfg, "data.games_file"),
        "metadata": require(cfg, "data.metadata_file"),
    }
    resolved = {name: root / filename for name, filename in files.items()}

    missing = [str(p) for p in resolved.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"raw corpus incomplete under {root}: missing {', '.join(missing)}. "
            "Set GAMEREC_DATA if the corpus lives elsewhere."
        )
    return resolved


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def eligible_users(users_csv: Path, *, min_reviews: int) -> np.ndarray:
    """User ids with at least `min_reviews` reviews, from `users.csv`.

    `users.csv` is 193 MB and its `reviews` column exactly reproduces the
    per-user interaction counts in the 2.0 GB `recommendations.csv` — verified:
    it sums to 41,154,794, the review file's row count, and `>= 5` yields
    1,910,831 users either way. So eligibility costs a 193 MB read instead of a
    2 GB one.
    """
    users = pd.read_csv(
        users_csv,
        usecols=["user_id", "reviews"],
        dtype={"user_id": "int32", "reviews": "int32"},
    )
    return np.sort(users.loc[users["reviews"] >= min_reviews, "user_id"].to_numpy())


def sample_users(eligible: np.ndarray, *, n: int, seed: int) -> np.ndarray:
    """Draw `n` users, reproducibly and **nested** under a growing `n`.

    `permutation(...)[:n]` means sample(120k) is a subset of sample(160k) is a
    subset of sample(200k). `rng.choice(size=n)` would reshuffle for every `n`,
    so re-tuning the subsample size would change *which* users you got and not
    just how many — turning a size change into an unrelated data change, with
    the metric shift attributed to the wrong cause.
    """
    if n >= len(eligible):
        return eligible
    rng = np.random.default_rng(seed)
    return np.sort(rng.permutation(eligible)[:n])


def load_interactions(
    reviews_csv: Path,
    *,
    keep_users: np.ndarray,
    chunk_rows: int = 4_000_000,
) -> pd.DataFrame:
    """Stream the 2 GB review file, keeping only the sampled users' rows.

    Measured: 66 s, peak RSS under 1 GB, ~1.9 M rows surviving at a 160 k user
    sample.

    Two choices worth keeping:

    **Chunked pandas, not pyarrow.** `pyarrow.csv.read_csv` has no row
    predicate, so it materialises all 41 M rows (over 1.5 GB with the timestamp
    column) before anything can be filtered — the exact thing being avoided.
    pyarrow is used for *writing* parquet, where it is the right tool.

    **A boolean mask array, not `Series.isin`.** Indexing a 14 MB bool array is
    far cheaper than a hash lookup per row across 41 M rows. The bounds guard
    is mandatory, not defensive: user ids run above the sampled maximum, and
    without it the mask lookup is an IndexError partway through a four-minute
    run.
    """
    mask = np.zeros(int(keep_users.max()) + 1, dtype=bool)
    mask[keep_users] = True

    kept: list[pd.DataFrame] = []
    reader = pd.read_csv(
        reviews_csv,
        usecols=_REVIEW_COLS,
        dtype=_REVIEW_DTYPES,
        parse_dates=["date"],
        chunksize=chunk_rows,
    )
    for chunk in reader:
        uid = chunk["user_id"].to_numpy()
        sub = chunk[uid < mask.shape[0]]
        if sub.empty:
            continue
        kept.append(sub[mask[sub["user_id"].to_numpy()]])

    if not kept:
        return pd.DataFrame(columns=_REVIEW_COLS)
    out = pd.concat(kept, ignore_index=True)
    return out.rename(columns={"date": "ts"})


def load_games(games_csv: Path) -> pd.DataFrame:
    """Catalog metadata: title, release date, platforms, price, Steam rating."""
    return pd.read_csv(
        games_csv,
        usecols=[
            "app_id",
            "title",
            "date_release",
            "win",
            "mac",
            "linux",
            "rating",
            "positive_ratio",
            "user_reviews",
            "price_final",
            "steam_deck",
        ],
        dtype={
            "app_id": "int32",
            "title": "string",
            "rating": "string",
            "positive_ratio": "int16",
            "user_reviews": "int32",
            "price_final": "float32",
            "win": "bool",
            "mac": "bool",
            "linux": "bool",
            "steam_deck": "bool",
        },
        parse_dates=["date_release"],
    )


def load_metadata(metadata_json: Path) -> pd.DataFrame:
    """Description and community tags, from a JSONL file.

    20.4% of games have an empty description and 2.4% have no tags. Both are
    kept and flagged rather than dropped — `has_text` is what the day-zero
    sampler filters on, and an item with no text is still a legitimate catalog
    entry for every other purpose.
    """
    records = []
    with metadata_json.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                obj = json.loads(line)
                records.append(
                    (obj["app_id"], (obj.get("description") or "").strip(), obj.get("tags") or [])
                )
    meta = pd.DataFrame(records, columns=["app_id", "description", "tags"])
    meta["app_id"] = meta["app_id"].astype("int32")
    return meta


# ---------------------------------------------------------------------------
# Building the catalog table
# ---------------------------------------------------------------------------


def build_items(
    games: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    lookup: np.ndarray,
    counts: pd.Series,
    train_counts: dict[str, pd.Series],
    day_zero_ids: np.ndarray,
    day_zero_band: np.ndarray,
    top_tags: int = 25,
) -> pd.DataFrame:
    """One row per catalog item, indexed by dense `item_id`.

    `lookup[item_id] == app_id`, so row order *is* item id order. Every
    downstream stage indexes embeddings and score vectors by that row number.

    `primary_tags` is the genre proxy: this corpus has 441 free-text community
    tags, not the 22 curated genres the project docs originally assumed.
    Intersecting with the corpus-wide top `top_tags` gives a small, stable
    vocabulary for `Evidence.candidate_genres` without inventing a taxonomy.
    """
    items = pd.DataFrame({"item_id": np.arange(len(lookup), dtype="int32"), "app_id": lookup})
    items = items.merge(games, on="app_id", how="left").merge(metadata, on="app_id", how="left")

    items["tags"] = items["tags"].apply(lambda t: t if isinstance(t, list) else [])
    items["description"] = items["description"].fillna("").astype("string")

    exploded = items["tags"].explode().dropna()
    common = set(exploded.value_counts().head(top_tags).index)
    items["primary_tags"] = items["tags"].apply(lambda ts: [t for t in ts if t in common])

    items["has_text"] = (items["description"].str.len() > 0) | (items["tags"].str.len() > 0)
    items["n_interactions"] = items["item_id"].map(counts).fillna(0).astype("int32")
    for split, series in train_counts.items():
        items[f"n_train_{split}"] = items["item_id"].map(series).fillna(0).astype("int32")

    band = pd.Series(-1, index=items.index, dtype="int8")
    band.loc[items["item_id"].isin(day_zero_ids)] = (
        pd.Series(day_zero_band, index=pd.Index(day_zero_ids))
        .reindex(items.loc[items["item_id"].isin(day_zero_ids), "item_id"])
        .to_numpy()
    )
    items["day_zero_band"] = band
    items["is_day_zero"] = items["item_id"].isin(day_zero_ids)

    return items


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_artifacts(
    items: pd.DataFrame,
    sequences: pd.DataFrame,
    splits: dict[str, Any],
    stats: dict[str, Any],
    out_dir: Path,
) -> None:
    """Write the four artifacts, flat, into `out_dir`.

    **Flat is forced, not stylistic.** `Manifest.write()` hashes only top-level
    files, while `hub.push_artifact` uploads recursively and
    `hub.pull_artifact` uses a single-level glob. A subdirectory — which is
    exactly what `to_parquet(partition_cols=...)` produces — would upload
    unhashed, escaping the provenance stamp, and would not come back down on a
    pull. At 30 MB partitioning buys nothing anyway.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    items.to_parquet(out_dir / "items.parquet", compression="zstd", index=False)
    sequences.to_parquet(out_dir / "sequences.parquet", compression="zstd", index=False)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2, default=str) + "\n")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str) + "\n")


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def prepare(
    cfg: Mapping[str, Any],
    out_dir: Path,
    *,
    seed: int,
    n_users_override: int | None = None,
) -> dict[str, Any]:
    """Run stage 01 end to end. Returns the flat stats dict for the manifest.

    The ordering below is load-bearing in three places, each marked in the code:
    positions are recomputed after k-core; the temporal cutoff is taken before
    the holdout; and the holdout is applied to both splits identically, after
    the natural roles are assigned.
    """
    files = raw_inputs(cfg)
    stats: dict[str, Any] = {"stage": "01_prep"}

    min_user = int(require(cfg, "protocol.min_user_interactions"))
    min_item = int(require(cfg, "protocol.min_item_interactions"))
    n_users = int(n_users_override or require(cfg, "protocol.user_subsample"))

    # --- interactions ------------------------------------------------------
    eligible = eligible_users(files["users"], min_reviews=min_user)
    sample = sample_users(eligible, n=n_users, seed=seed)
    df = load_interactions(files["reviews"], keep_users=sample)

    stats["raw.n_users_eligible"] = len(eligible)
    stats["subsample.n_requested"] = n_users
    stats["subsample.n_found"] = len(sample)
    stats["subsample.n_interactions"] = len(df)

    df = protocol.assign_positions(df, ts_col="ts", tiebreak_col="review_id")

    n_before = len(df)
    if require(cfg, "protocol.dedupe_consecutive"):
        df = protocol.dedupe_consecutive(df, item_col="app_id")
    stats["dedupe.enabled"] = bool(require(cfg, "protocol.dedupe_consecutive"))
    stats["dedupe.n_rows_removed"] = int(n_before - len(df))

    df, n_iters = protocol.k_core(df, item_col="app_id", min_user=min_user, min_item=min_item)
    stats["kcore.n_iterations"] = n_iters
    stats["kcore.n_rows_dropped"] = int(n_before - len(df))

    # Positions are stale after k-core dropped rows — recompute before the
    # splits read rev_position.
    df = protocol.assign_positions(df, ts_col="ts", tiebreak_col="review_id")

    dense, lookup = protocol.densify_ids(df["app_id"])
    df["item_id"] = dense

    # --- catalog -----------------------------------------------------------
    games = load_games(files["games"])
    metadata = load_metadata(files["metadata"])
    counts = df["item_id"].value_counts()

    # --- splits ------------------------------------------------------------
    # Cutoff before the holdout: it describes when the data happened, and must
    # not shift depending on which items were carved out.
    cutoff = protocol.temporal_cutoff(
        df, ts_col="ts", quantile=float(require(cfg, "protocol.temporal_cutoff_quantile"))
    )
    role_loo = protocol.loo_roles(df)
    role_temporal = protocol.temporal_roles(df, ts_col="ts", cutoff=cutoff)

    # --- day-zero holdout --------------------------------------------------
    catalog = pd.DataFrame({"item_id": np.arange(len(lookup), dtype="int32"), "app_id": lookup})
    catalog = catalog.merge(games[["app_id", "date_release"]], on="app_id", how="left")
    catalog = catalog.merge(metadata, on="app_id", how="left")
    catalog["tags"] = catalog["tags"].apply(lambda t: t if isinstance(t, list) else [])
    catalog["description"] = catalog["description"].fillna("")
    has_text = (catalog["description"].str.len() > 0) | (catalog["tags"].str.len() > 0)
    if not require(cfg, "protocol.day_zero_require_text"):
        has_text = pd.Series(True, index=catalog.index)

    dz_ids, dz_band = protocol.sample_day_zero(
        catalog["item_id"].to_numpy(),
        catalog["date_release"].to_numpy(),
        catalog["item_id"].map(counts).fillna(0).to_numpy(),
        has_text.to_numpy(),
        n_items=int(require(cfg, "protocol.day_zero_holdout_items")),
        pool=int(require(cfg, "protocol.day_zero_recency_pool")),
        bands=int(require(cfg, "protocol.day_zero_bands")),
        seed=seed,
    )
    is_dz = df["item_id"].isin(dz_ids)

    role_loo = protocol.apply_day_zero_holdout(role_loo, is_dz)
    role_temporal = protocol.apply_day_zero_holdout(role_temporal, is_dz)

    df["is_day_zero"] = is_dz
    df["role_loo"] = role_loo.astype("category")
    df["role_temporal"] = role_temporal.astype("category")

    # The T1.2 invariant. Assert, don't merely record: a day-zero item with
    # training interactions makes the whole claim meaningless, and nothing
    # downstream would notice.
    for split in ("loo", "temporal"):
        leaked = int(((df[f"role_{split}"] == protocol.TRAIN) & df["is_day_zero"]).sum())
        if leaked:
            raise CorpusError(
                f"{leaked} day-zero training rows survived in the {split} split — "
                "the day-zero claim cannot be measured from this artifact."
            )

    # --- assemble ----------------------------------------------------------
    train_counts = {
        split: df.loc[df[f"role_{split}"] == protocol.TRAIN, "item_id"].value_counts()
        for split in ("loo", "temporal")
    }
    items = build_items(
        games,
        metadata,
        lookup=lookup,
        counts=counts,
        train_counts=train_counts,
        day_zero_ids=dz_ids,
        day_zero_band=dz_band,
        top_tags=int(require(cfg, "embed.top_tags")),
    )

    sequences = df[
        [
            "user_id",
            "item_id",
            "ts",
            "position",
            "rev_position",
            "n_user",
            "is_recommended",
            "hours",
            "is_day_zero",
            "role_loo",
            "role_temporal",
        ]
    ].copy()
    for col in ("position", "rev_position", "n_user"):
        sequences[col] = sequences[col].astype("int16")

    stats.update(_final_stats(df, items, counts, cutoff, dz_ids))
    splits = _build_splits(cfg, df, items, cutoff, dz_ids, dz_band, seed, stats)

    # A capped run produces a deliberately different shape, so the expectation
    # check would always fire. It is a guard against the corpus or the filter
    # changing underneath a real run, not against being asked for a small one.
    if n_users_override is None:
        _check_expectations(cfg, stats)

    write_artifacts(items, sequences, splits, stats, out_dir)
    return stats


def _final_stats(
    df: pd.DataFrame,
    items: pd.DataFrame,
    counts: pd.Series,
    cutoff: pd.Timestamp,
    dz_ids: np.ndarray,
) -> dict[str, Any]:
    """Flat, dotted keys — so comparing runs is a glob and a `json_normalize`."""
    lengths = df.groupby("user_id", sort=False).size()
    out: dict[str, Any] = {
        "final.n_users": int(df["user_id"].nunique()),
        "final.n_items": len(items),
        "final.n_interactions": len(df),
        "final.seq_len_mean": round(float(lengths.mean()), 3),
        "final.seq_len_median": int(lengths.median()),
        "final.seq_len_p95": int(lengths.quantile(0.95)),
        "final.seq_len_max": int(lengths.max()),
        "final.item_pop_gini": round(protocol.gini(counts.to_numpy()), 4),
        "final.ts_min": str(df["ts"].min().date()),
        "final.ts_max": str(df["ts"].max().date()),
        "temporal.cutoff_ts": str(cutoff.date()),
        "text.n_items_without_any_text": int((~items["has_text"]).sum()),
        "text.pct_empty_description": round(float((items["description"].str.len() == 0).mean()), 4),
        "text.n_unique_tags": int(items["tags"].explode().dropna().nunique()),
        "quirks.n_items_reviewed_before_release": int(
            df.merge(items[["item_id", "date_release"]], on="item_id", how="left")
            .query("ts < date_release")["item_id"]
            .nunique()
        ),
    }
    for split in ("loo", "temporal"):
        role = df[f"role_{split}"]
        for label in (protocol.TRAIN, protocol.VAL, protocol.TEST, protocol.HOLDOUT_EXCLUDED):
            out[f"{split}.n_{label}"] = int((role == label).sum())
        dz_eval = df["is_day_zero"] & role.isin([protocol.VAL, protocol.TEST])
        out[f"day_zero.n_eval_{split}"] = int(dz_eval.sum())
        dz_train = items.loc[items["is_day_zero"], f"n_train_{split}"]
        out[f"day_zero.n_train_{split}"] = int(dz_train.sum())
        out[f"day_zero.n_items_without_{split}_eval"] = int(
            len(dz_ids) - df.loc[dz_eval, "item_id"].nunique()
        )
    out["day_zero.n_items"] = len(dz_ids)
    return out


def _build_splits(
    cfg: Mapping[str, Any],
    df: pd.DataFrame,
    items: pd.DataFrame,
    cutoff: pd.Timestamp,
    dz_ids: np.ndarray,
    dz_band: np.ndarray,
    seed: int,
    stats: dict[str, Any],
) -> dict[str, Any]:
    """The split declaration.

    Per-row membership lives in the two role columns of `sequences.parquet`;
    this file records the *rules*, the constants and the counts, and names the
    columns so nothing downstream hardcodes them. Inlining ~400k (user, item)
    pairs here would make a 15 MB JSON that is neither diffable nor greppable —
    which is the stated reason the format table chose JSON in the first place.
    """
    dz_items = items[items["is_day_zero"]]
    return {
        "dataset": require(cfg, "dataset"),
        "seed": seed,
        "sequences_file": "sequences.parquet",
        "items_file": "items.parquet",
        "n_users": stats["final.n_users"],
        "n_items": stats["final.n_items"],
        "n_interactions": stats["final.n_interactions"],
        "max_seq_len": int(require(cfg, "protocol.max_seq_len")),
        "max_seq_len_enforcement": "non-destructive: filter rev_position < max_seq_len",
        "splits": {
            "loo": {
                "kind": "loo",
                "role_column": "role_loo",
                "definition": (
                    "per user, chronological: rev_position 0 = test, 1 = val, >=2 = train"
                ),
                **{k.split(".", 1)[1]: v for k, v in stats.items() if k.startswith("loo.")},
            },
            "temporal": {
                "kind": "temporal",
                "role_column": "role_temporal",
                "definition": "global cutoff at the configured quantile of interaction timestamps",
                "cutoff_quantile": float(require(cfg, "protocol.temporal_cutoff_quantile")),
                "cutoff_ts": str(cutoff),
                **{k.split(".", 1)[1]: v for k, v in stats.items() if k.startswith("temporal.")},
            },
        },
        "day_zero": {
            "n_items": len(dz_ids),
            "selection": "popularity-stratified sample of the most recently released items",
            "recency_key": require(cfg, "protocol.day_zero_recency_key"),
            "recency_pool": int(require(cfg, "protocol.day_zero_recency_pool")),
            "bands": int(require(cfg, "protocol.day_zero_bands")),
            "require_text": bool(require(cfg, "protocol.day_zero_require_text")),
            "release_window": [
                str(dz_items["date_release"].min().date()),
                str(dz_items["date_release"].max().date()),
            ],
            "band_median_n_interactions": [
                int(dz_items.loc[dz_items["day_zero_band"] == b, "n_interactions"].median())
                for b in range(int(require(cfg, "protocol.day_zero_bands")))
            ],
            "item_ids": [int(i) for i in dz_ids],
            "app_ids": [int(a) for a in dz_items["app_id"]],
            "eval_selector": "sequences.parquet: is_day_zero & role_<split> in {val, test}",
        },
    }


def _check_expectations(cfg: Mapping[str, Any], stats: dict[str, Any]) -> None:
    """Fail loudly if the filter produced a shape nobody expected.

    Skipped when the expectations are null, which is the bootstrap path: run
    once to discover the real numbers, write them into the config, re-run. The
    config hash changes, and that is correct — a different filter is a
    different config.
    """
    tolerance = float(require(cfg, "data.expect_tolerance"))
    checks = (("expect_items", "final.n_items"), ("expect_sequences", "final.n_users"))
    for key, actual_key in checks:
        expected = cfg["data"].get(key)
        if expected is None:
            continue
        actual = stats[actual_key]
        drift = abs(actual - expected) / expected
        if drift > tolerance:
            raise CorpusError(
                f"{key}={expected} but got {actual} "
                f"({drift:.1%} drift, tolerance {tolerance:.0%}). "
                "The filter changed, or the corpus did. Do not proceed until you know which."
            )
