# Generative Game Recommender — project instructions

An LLM that recommends a game by **generating** it — emitting four semantic-ID tokens rather
than scoring a candidate list — and explains every recommendation from evidence you can audit.

**This repo is the whole world.** An earlier contracts-and-UI-first attempt lives on the
`setup_1` branch: frozen history, never imported, never depended on, never benchmarked
against. See `log_docs/DECISIONS.md` for why it was abandoned.

## Read every session

- Scope:        @log_docs/00_SCOPE.md
- Architecture: @log_docs/01_ARCHITECTURE.md
- Claims:       @log_docs/02_CLAIMS.md
- Decisions:    @log_docs/DECISIONS.md

## Stack

Python 3.11+, PyTorch. Steam only (~11,667 games, ~158k sequences). RQ-VAE semantic IDs +
SID-LLM (primary) vs item-ID SASRec (baseline) vs popularity (floor). Plain YAML configs.
Streamlit UI from phase 4.

## Layout

```
src/gamerec/core/       env · config · manifest · hub · seed · types   (no ML deps)
src/gamerec/<stage>/    data_prep · embed · rqvae · baselines · sidllm · retrieval · explain · evaluation
scripts/                thin CLI entrypoints — argparse, then call the package
tests/                  mirrors the package; `smoke` (CI) and `slow` (manual) markers
log_docs/               scope · architecture · claims · decisions · runlog · learning
```

## Commands

`make` may not be installed. From the repo root:

```
ruff check . && ruff format --check . && mypy && python -m pytest -m smoke
```

- Check: `make check` — ruff + mypy + smoke tests (what CI runs)
- Test:  `make test`  — smoke only, seconds

## Workflow

- **Work one phase at a time**, in the order in `00_SCOPE.md` §8.
- Use plan mode before multi-file changes. Run `make check` before saying "done".
- **A phase is done when all four hold:** it runs end-to-end · ruff and smoke tests pass · a
  `RUNLOG.md` entry records what ran where and what it scored · `log_docs/learning/<component>/`
  has `NOTES.md` + `QUIZ.md`. Update the README results table in the same pass.
- Any decision worth remembering gets a dated entry in `DECISIONS.md`, **with its reversal
  trigger**.

## Rules that are not negotiable

- **Full-catalog evaluation only.** No sampled negatives, anywhere (Krichene–Rendle).
- **No claim without its kill condition**, and report results that kill a claim as prominently
  as ones that confirm it.
- **No claimed win without p < 0.05** on a paired test, plus a bootstrap CI.
- **The interface between stages is an artifact on disk**, not a Python object. A stage reads
  the previous stage's files and writes its own — that is what lets stages run on different
  machines.
- **Every stage writes a `manifest.json`** including the hashes of the inputs it consumed.
- **Logic lives in `src/gamerec/`; `scripts/` only parses arguments.**
- **Never commit `data/` or `artifacts/`.** They live on HF Hub via `core/hub.py`.
- **No path is hardcoded outside `core/env.py`.** The repo must clone-and-run on Kaggle, the
  NVIDIA laptop and the Mac.

## Hardware

| machine | role | note |
|---|---|---|
| Kaggle T4/P100 | all training | pre-Ampere: **fp16, not bf16**. 12-hour sessions; `/kaggle/working` is wiped — push artifacts before the session ends |
| NVIDIA laptop (36 GB / 6 GB VRAM) | inference, UI, demos | |
| M2 Mac (8 GB, MPS) | prep, embeddings, evaluation, docs | no CUDA |

## Git

The user runs all git commands themselves. Propose them; do not execute them.
