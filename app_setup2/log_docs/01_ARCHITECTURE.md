# 01 · Architecture

*How the code is organised and why. Read `00_SCOPE.md` first for what we're building.*

**Last updated:** 2026-08-11

---

## 1 · The one decision everything else follows from

**The interface between components is a file on disk, not a Python class.**

Each component reads the previous stage's artifacts and writes its own. There is no shared object
graph, no dependency injection, no Protocol that every component must satisfy.

This is not a style preference. It is forced by the hardware: training runs on Kaggle, inference and
the UI run on the NVIDIA laptop, and data prep and evaluation run on the Mac. **A stage on Kaggle
and a stage on the laptop cannot share a Python object.** They can only share a file. Any
abstraction that pretends otherwise is fiction that will be discovered the first time a session
switches machines.

What we get for free by accepting it:

- **Any stage can be re-run alone.** Re-train the RQ-VAE without touching data prep.
- **Any stage can be inspected.** `sids.parquet` opens in pandas. A `Protocol` does not.
- **Stages are debuggable across machines**, which is the actual working pattern here.
- **Caching is trivial** — if the artifact exists and its input hashes match, skip the stage.

### What this replaces, and why

The previous attempt at this project defined a 14-method `RecommenderService` Protocol before a
single model existed, then built a 646-line synthetic stub to satisfy it, then built the entire UI
against that stub. Three consequences: the interface was designed against imagination rather than
against a working pipeline; the stub's behaviour became the de-facto specification; and the first
real recommendation was scheduled to arrive at component 11 of 14.

**One facade class arrives at phase 4**, not phase 0 — `gamerec/recommender.py`, written when there
are two real lanes to unify and real artifacts to load. It is a plain class. If a second
implementation ever genuinely needs to exist, the Protocol gets extracted *then*, from working code.

---

## 2 · Layout

```
.
├── log_docs/            scope · architecture · claims · decisions · runlog · learning
├── configs/             plain YAML, one per stage
├── data/                gitignored — raw Steam corpus
├── artifacts/           gitignored — stage outputs, mirrored to HF Hub
├── src/gamerec/
│   ├── core/            env · config · manifest · hub · seed · types      (no ML)
│   ├── data_prep/       steam.py · protocol.py
│   ├── embed/           text.py · encoder.py
│   ├── rqvae/           model.py · train.py · assign.py
│   ├── baselines/       popularity.py · sasrec.py
│   ├── sidllm/          sft_data.py · tokenizer.py · train.py · trie.py · decode.py
│   ├── retrieval/       faiss_index.py · covis.py · fusion.py
│   ├── explain/         evidence.py · explainer.py · judge.py
│   ├── evaluation/      metrics.py · protocols.py · stats.py · report.py
│   └── recommender.py   the facade — the only module ui/ imports        (phase 4)
├── scripts/             thin CLI entrypoints, one per stage
├── notebooks/           kaggle_train.ipynb
├── ui/                  thin Streamlit                                   (phase 4)
└── tests/               mirrors the package
```

**One folder per component**, so the ladder is visible in the tree before any of it is built. Empty
`__init__.py` files exist from day one for exactly that reason.

**Logic lives in `src/gamerec/`; `scripts/` only parses arguments and calls it.** A script should be
short enough to read in one screen. This keeps every component importable and testable without
running a CLI, and keeps the Kaggle notebook to three lines per stage.

---

## 3 · The artifact schema

```
artifacts/steam/
  01_prep/    items.parquet · sequences.parquet · splits.json · stats.json · manifest.json
  02_embed/   item_emb.npy (N,384) · row_index.json · manifest.json
  03_rqvae/   rqvae.pt · codebooks.npy · sids.parquet · codebook_stats.json · manifest.json
  04_sasrec/  sasrec.pt · metrics.json · manifest.json
  05_sidllm/  adapter/ · sid_vocab.json · trie.pkl · metrics.json · manifest.json
  06_eval/    per_user.parquet · results.json · report.md
```

**Numbering follows data dependency, not build order.** `06_eval` is numbered last because it
consumes everything — but the eval *harness* is written in phase 1, before any model exists. Those
are different things and conflating them is how projects end up grading their own homework.

### Formats, and why

| format | used for | why |
|---|---|---|
| **parquet** | tables (items, sequences, SIDs, per-user metrics) | typed, compressed, columnar; a 2 M-row sequence table is small and loads fast |
| **npy** | the embedding matrix | one dense float array; nothing else needed |
| **json** | splits, stats, metrics, manifests | human-readable, diffable, greppable |
| **pt** | model weights | torch native |

Metrics are **flat JSON** deliberately — comparing runs is then a glob and a `pd.json_normalize`,
not a bespoke parser.

### `manifest.json` — the provenance stamp

Every stage writes one:

```json
{
  "stage": "03_rqvae",
  "git_sha": "a1b2c3d",
  "git_dirty": false,
  "config_hash": "sha1:9f8e7d6c",
  "seed": 42,
  "machine": "kaggle",
  "started_at": "2026-08-11T14:02:11Z",
  "wall_seconds": 1840,
  "inputs": {"02_embed": "sha1:44ab19f0"},
  "outputs": {"sids.parquet": "sha1:7c1de882"}
}
```

**Moving artifacts between machines is `scripts/sync.py`** — push, pull, and a `status` that
compares local against remote before you overwrite anything. Every transfer is hash-checked
against the manifest. Runbook: [`04_SYNC.md`](04_SYNC.md).

The `inputs` field is the load-bearing one. When work moves between three machines, the failure mode
is not a crash — it is silently training on last week's embeddings. Recording input hashes makes a
stale artifact **detectable**, and every stage checks them before it runs.

---

## 4 · `core/` — the shared floor

Small, no ML dependencies, imported by everything.

- **`env.py`** — detects `kaggle` / `laptop` / `mac` from the environment and resolves `DATA_ROOT`
  and `ARTIFACT_ROOT` accordingly. On Kaggle these are `/kaggle/input` and `/kaggle/working`; locally
  they are `./data` and `./artifacts`. **No path is ever hardcoded anywhere else.** This one module
  is what makes the repo clone-and-run on all three machines.
- **`config.py`** — YAML → frozen dataclass, plus a stable hash of the resolved config.
- **`manifest.py`** — writes and verifies the stamp above.
- **`hub.py`** — `push_artifact(stage)` / `pull_artifact(stage)` against a private HF Hub repo.
  Imports without a token; fails only at call time, so CI never needs a secret.
- **`seed.py`** — seeds python / numpy / torch from one number.
- **`types.py`** — the handful of dataclasses that cross component boundaries.

---

## 5 · Configuration: plain YAML, not Hydra

One YAML per stage in `configs/`, loaded into a frozen dataclass and hashed.

**Why not Hydra**, given the earlier build notes recommended it: its two real payoffs are multirun
sweeps and composed config groups. The only sweep in scope is the RQ-VAE grid, which is a 15-line
loop in `scripts/train_rqvae.py`. Its per-run timestamped output directory also actively fights our
artifact layout, which is keyed by **stage** so that stages can be re-run independently and cached by
input hash. `core/config.py` is ~60 lines and covers everything we need.

Recorded in `DECISIONS.md` with the trigger that would reverse it: if we end up running more than
two genuine hyperparameter sweeps, Hydra earns its place.

---

## 6 · Testing

Top-level `tests/`, mirroring the package. Two markers:

- **`smoke`** — no data, no GPU, runs in seconds. This is what CI runs on every push.
- **`slow`** — needs artifacts or a GPU. Run manually.

The bar is deliberately not "test everything". It is: **every pure function that encodes a rule we
would otherwise get wrong silently.** Concretely — the 5-core filter converging, consecutive-repeat
dedupe, the leave-one-out split not leaking the target into training, NDCG matching a hand-computed
value, the trie only ever emitting valid addresses, and the config hash being stable across
processes. Training loops are not unit-tested; they are checked by their metrics.

---

## 7 · What runs where

| stage | machine | why |
|---|---|---|
| data prep | M2 | pandas on 2 M rows; no GPU needed |
| eval harness | M2 | one matmul over 14,624 items |
| popularity | M2 | it's a `value_counts` |
| SASRec | Kaggle | minutes on a T4; hours on MPS |
| embeddings | M2 | 14,624 short strings through bge-small — minutes on MPS |
| RQ-VAE | Kaggle | small model, but the sweep multiplies it |
| SID-LLM | Kaggle | the only stage that genuinely needs a real GPU |
| retrieval, UI, explanations, demos | laptop | 6 GB VRAM serves a 0.6B model comfortably |

Kaggle's T4/P100 are pre-Ampere: **fp16, not bf16**. Sessions cap at 12 hours and `/kaggle/working`
is wiped — hence `hub.py`, and hence pushing artifacts *before* a session ends rather than after.
