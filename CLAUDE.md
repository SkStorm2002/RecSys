# Generative Game Recommender (v2)

An LLM that recommends a game by **generating** it — emitting four semantic-ID tokens
rather than scoring a candidate list — and explains every recommendation from evidence
you can audit.

## Stack

- Python 3.12, PyTorch. RQ-VAE semantic IDs + SID-LLM (primary) vs item-ID SASRec
  (baseline) vs popularity (floor), on Amazon Reviews 2023 Video Games **and** Steam.
- Hydra structured config; per-run outputs in `runs/<run_name>/` with a `manifest.json`
  provenance stamp (git SHA + config hash + seed).
- Streamlit multipage UI (`st.navigation`) in `ui/`.

## Layout

```
src/recsys/contracts/   the seam — Protocol + dataclasses. Depends on nothing.
src/recsys/serving/     RecommenderService implementations (stub, v1 adapter, engine)
src/recsys/<stage>/     data · embed · quantize · models · retrieval · sidllm · explain · rag
ui/                     Streamlit pages + components
learning/<component>/   NOTES.md + QUIZ.md per component
```

Every component owns a `tests/` folder beside it. Tests are marked `smoke` (no artifacts,
runs in CI), `artifacts` (needs `../artifacts/`), or `slow` (GPU/training).

## Commands

- Check:    `make check`      — ruff + mypy + smoke tests (what CI runs)
- Test:     `make test`       — smoke only, seconds
- UI:       `make ui-stub`    — Streamlit against the synthetic backend, no artifacts needed
- Format:   `make fmt`

`make` is not installed on this machine (`sudo apt install make` to get it). Until then,
run from `app_v2/` with `B=../vevn_recsys/bin`:

```
$B/ruff check . && $B/ruff format --check . && $B/mypy && $B/python -m pytest -m smoke
```

## Spec (read every session)

- Problem statement: @docs/PROBLEM_STATEMENT.md
- Build notes:       @docs/BUILD_NOTES.md
- Component ladder:  @docs/COMPONENT_MAP.md
- Change log:        @docs/CHANGELOG.md

## Workflow (IMPORTANT)

- Work ONE component at a time, in `COMPONENT_MAP.md` order:
  resync → plan → build → verify → teach.
- Use plan mode before multi-file changes. Verify with `make check` before saying "done".
- After each component, invoke `/teach-component <name>`, then optionally the
  `quizmaster` agent to be interviewed on it.
- If the spec or build notes change, add a dated entry to `docs/CHANGELOG.md`.

## Rules that are not negotiable

- **Nothing bypasses `recsys.contracts`.** The UI imports the Protocol, never a model.
- **Every `RecommenderService` inherits `RecommenderServiceContract`.** A Protocol without
  a shared conformance suite is just a comment.
- **Full-catalog evaluation only.** No sampled negatives, anywhere (Krichene–Rendle).
- **No claim without its kill condition**, and report results that kill a claim.
- **Never commit `data/` or `artifacts/`** — `artifacts/06_chat` alone is 17 GB.

## Git

The user runs all git commands themselves. Propose them; do not execute them.
