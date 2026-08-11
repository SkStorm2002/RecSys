# Generative Game Recommender

**A recommender that *generates* the game you should play next — emitting four semantic-ID
tokens instead of scoring all 14,624 candidates — and explains the recommendation from
evidence you can audit.**

Sequential recommendation on Steam, comparing generative retrieval over RQ-VAE semantic IDs
against a capacity-matched item-ID SASRec baseline and a popularity floor. Full-catalog
evaluation, bootstrap confidence intervals, and a stated kill condition for every claim.

> **Status: phase 1 of 9 complete.** Steam is prepped — 158,685 sequences over 14,624 games —
> and the evaluation harness is built and validated against instruments whose scores are
> arithmetic. **No model has been evaluated yet**; every model row below is an empty slot. This
> banner tracks reality — see [`log_docs/RUNLOG.md`](log_docs/RUNLOG.md) for what has actually run.

---

## The idea in sixty seconds

Every game gets a short **address** — four small integers derived from its text, so similar
games share leading numbers, like postcodes:

```
Hollow Knight  →  (12, 45, 200, 1)
Ori            →  (12, 45, 187, 0)      shares (12,45) — same neighbourhood
Forza Horizon  →  (41,  3,  88, 0)      shares nothing
```

A small language model, with those codes added to its vocabulary, is trained to **say the
address** of your next game. Four tokens, decoded under a trie so it can never name a game
that doesn't exist.

Three things fall out that an item-ID model cannot have:

| | |
|---|---|
| **Cost is flat in catalog size** | four tokens, whether the catalog holds 14,624 games or 10 million. The baseline touches every item, every request. |
| **A game released yesterday is recommendable** | it has a description, so it gets an address, so it lands beside genuinely similar games. No retraining. The baseline has no embedding row for it at all. |
| **There's a reason you can point at** | a shared prefix is *the structure the model actually used*, not a story invented afterwards. |

The third one is what this project is really about. The first two are the machinery that
makes it possible.

---

## Results

Empty until measured. Populated as phases land.

**Ranking — full catalog, Steam (14,624 items), leave-one-out**

| model | R@10 | NDCG@10 | MRR@10 | coverage | Gini |
|---|---|---|---|---|---|
| popularity floor | | | | | |
| item-ID SASRec (d=256, L=4) | | | | | |
| **SID-LLM (beam=20)** | | | | | |
| SID-LLM + dense fusion | | | | | |

*Reference points for sanity-checking, from LIGER on Steam: dense retrieval R@10 = 0.201,
TIGER = 0.190.*

**The scale every row above sits on.** Not model results — the harness measured against answers
that are arithmetic, so the ruler is trustworthy before anything is weighed with it:

| instrument | NDCG@10 | Recall@10 | what it proves |
|---|---|---|---|
| oracle (best possible ranking) | **1.00000** | 1.00000 | the ideal-ranking normalisation is right |
| random (uniform over unseen) | 0.00027 | **0.00061** | matches the analytic floor 10/14,624 = 0.00068 |

The random row is also the **kill condition for the day-zero claim** — that claim dies if
SID-LLM lands here. Full detail in [`RUNLOG.md`](log_docs/RUNLOG.md).

**Cold start — day-zero items (zero training interactions)**

| model | R@10 | NDCG@10 |
|---|---|---|
| item-ID SASRec | | *(random floor by construction)* |
| SID-LLM (raw) | | |
| SID-LLM + fusion | | |

**The ablation that decides whether "semantic" means anything**

| IDs | NDCG@10 |
|---|---|
| semantic (RQ-VAE) | |
| random hierarchical, identical capacity | |

---

## What this claims, and what would kill it

Full detail in [`log_docs/02_CLAIMS.md`](log_docs/02_CLAIMS.md).

**Note what the accuracy claim does not say.** It does not promise a win. LIGER measured
dense retrieval beating TIGER on Steam at exactly this scale, so a small loss is the expected
outcome — and a measured cost reported beside three capabilities the baseline structurally
lacks is a more defensible result than a claimed win the literature says won't materialise.

- **Tier 0 · validity gate** — do the addresses mean anything? Semantic vs random
  hierarchical IDs at identical capacity. *Killed if random ties.* Runs first, because it can
  invalidate everything below.
- **Tier 1** — what generation *costs* in accuracy · day-zero items · grounded explanations ·
  flat cost in catalog size.
- **Tier 2 · deferred** — new-user cold start · free-text intent · supervision scaling curve.

Two rules hold everywhere: **full-catalog evaluation, no sampled negatives** (Krichene &
Rendle showed sampled metrics don't preserve comparisons between models, not even in
expectation), and **no claimed win without p < 0.05** on a paired test plus a bootstrap CI.

---

## Architecture

**The interface between stages is an artifact on disk, not a Python object.** Each stage reads
the previous stage's files and writes its own. That's forced by the hardware — training runs
on Kaggle, inference on a laptop, prep and evaluation on a Mac, and those cannot share an
object graph. It also means any stage can be re-run, inspected or cached alone.

```
src/gamerec/
  core/         env · config · manifest · hub · seed · types      (no ML deps)
  data_prep/    Steam → sequences, 5-core, splits, day-zero holdout
  embed/        canonical short text → frozen bge-small → 384-d
  rqvae/        residual quantization → semantic IDs
  baselines/    popularity floor · item-ID SASRec
  sidllm/       sliding-window SFT · Qwen3-0.6B + LoRA · trie · beam search
  retrieval/    FAISS · co-visitation · fusion
  explain/      evidence payload · grounded explainer · faithfulness judge
  evaluation/   full-catalog metrics · bootstrap CIs · paired tests
```

Logic lives in the package; `scripts/` only parses arguments and calls it. Every artifact
carries a `manifest.json` recording the git SHA, config hash, seed, machine — and **the hashes
of the inputs it consumed**, so a stale artifact is detectable rather than silently used.

See [`log_docs/01_ARCHITECTURE.md`](log_docs/01_ARCHITECTURE.md).

---

## Running it

```bash
pip install -e ".[dev]"          # core only — no torch, enough for tests
pip install -e ".[ml]"           # the pipeline stages
```

Stages run in dependency order; each is independently re-runnable:

```bash
make prep      # 01 · Steam → sequences, splits, day-zero holdout
make embed     # 02 · canonical text → embeddings
make rqvae     # 03 · embeddings → semantic IDs
make sasrec    # 04 · baseline
make sidllm    # 05 · the generative recommender
make eval      # 06 · full-catalog metrics for every lane
make ui        # Streamlit demo (needs artifacts)

make check     # ruff + mypy + smoke tests — what CI runs
```

**Artifacts move between machines via a private Hugging Face Hub repo.** Nothing large ever
enters git.

```bash
python scripts/sync.py status      # local vs remote, before you overwrite anything
python scripts/sync.py push 01_prep
python scripts/sync.py pull --all
```

Every transfer is hash-checked against the artifact's manifest — a truncated parquet loads
fine in pandas, so the check is the point. Setup and the full runbook:
[`log_docs/04_SYNC.md`](log_docs/04_SYNC.md).

| machine | role |
|---|---|
| Kaggle (T4/P100, fp16) | all training |
| NVIDIA laptop (6 GB VRAM) | inference, UI, demos |
| M2 Mac | data prep, embeddings, evaluation |

---

## Documentation

| | |
|---|---|
| [`log_docs/00_SCOPE.md`](log_docs/00_SCOPE.md) | **start here** — what we're building, in plain words, in order |
| [`log_docs/01_ARCHITECTURE.md`](log_docs/01_ARCHITECTURE.md) | code structure, artifact schema, and why the seam is a file |
| [`log_docs/02_CLAIMS.md`](log_docs/02_CLAIMS.md) | every claim, its metric, its kill condition |
| [`log_docs/03_DATA.md`](log_docs/03_DATA.md) | the raw corpus, how it becomes the artifacts, what each code file does |
| [`log_docs/04_SYNC.md`](log_docs/04_SYNC.md) | moving artifacts between Kaggle, the laptop and the Mac |
| [`log_docs/DECISIONS.md`](log_docs/DECISIONS.md) | dated choices and the reasoning, each with a reversal trigger |
| [`log_docs/RUNLOG.md`](log_docs/RUNLOG.md) | what was actually run, where, and what it scored |
| [`log_docs/learning/`](log_docs/learning/) | the concepts from first principles, written to be read cold |

---

## What this is not

- **Not a production system** — no online A/B test, no traffic, no SLA.
- **Not a claim of state-of-the-art** — one baseline and one floor, deliberately.
- **Not a measure of enjoyment** — a Steam purchase is not a finished playthrough.
- **Not mechanistic interpretability** — explanations are faithful to an *evidence payload*,
  not to the model's internal computation. Auditable post-hoc rationalisations, and the
  writeup says so.

---

## References

- **TIGER** — Rajput et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023
  ([arXiv:2305.05065](https://arxiv.org/abs/2305.05065)). The method this follows.
- **LIGER** — *Unifying Generative and Dense Retrieval*
  ([arXiv:2411.18814](https://arxiv.org/abs/2411.18814)). Documents the two failure modes this
  build budgets for: losing to dense retrieval at small scale, and ~0.0 cold-start recall.
- **SASRec** — Kang & McAuley, ICML 2018. The baseline, and the source of the Steam corpus.
- **Krichene & Rendle** — *On Sampled Metrics for Item Recommendation*, KDD 2020. Why every
  number here is full-catalog.
- **Ferrari Dacrema et al.** — *Are We Really Making Much Progress?*, RecSys 2019. Why the
  popularity floor is a first-class lane.
