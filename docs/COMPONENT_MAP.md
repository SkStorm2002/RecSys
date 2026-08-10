# Component Map — the build ladder

*The one-component-at-a-time plan. Each rung is small enough to build, smoke-test and
teach in a session, and each depends only on rungs above it. `PROBLEM_STATEMENT.md` says
what to build and why; this says in what order and where each piece lives.*

Status: ✅ done · 🔨 in progress · ⬜ not started

---

## 0 · The rule that makes this work

**Everything talks through `recsys.contracts`.** The UI imports the Protocol, never a
model. Each backend component implements or feeds a `RecommenderService`, and all of them
are held to the *same* inherited test suite (`contracts/conformance.py`).

The practical consequence: the UI is built once, against the stub, and does not change
when stages 01–06 land. Swapping the RQ-VAE config or turning LIGER fusion on is
"instantiate a different service", not "edit the app".

```
                    ┌──────────────────────────┐
   ui/  ───────────▶│  RecommenderService      │◀─── StubService   (C0 ✅)
   evaluation/ ────▶│  (Protocol, contracts/)  │◀─── Engine        (C11)
                    └──────────────────────────┘
```

---

## 1 · The ladder

| # | component | path | depends on | delivers / claim |
|---|---|---|---|---|
| **C0** | **Contracts + scaffold** ✅ | `src/recsys/contracts/`, `pyproject.toml`, CI | — | The seam. Evidence contract (§6) is executable: `claim_surface()`, `violations()`, `with_candidate()` |
| **C1** | **UI shell + design system** ✅ | `ui/` | C0 | Design tokens, cards, evidence chips, lane columns + disagreement analysis, typed session state, `st.navigation` shell. Runs against the stub |
| **C2** | **UI pages** 🔨 | `ui/pages/*.py` | C1 | Onboarding · For You · Chat · Evidence · Day-Zero · Research · Status |
| **C3** | **Config + provenance** ⬜ | `conf/`, `src/recsys/runctx/` | C0 | Hydra structured config, `run_dir`, `manifest.json` (git SHA + config hash + pip hash + seed), train/serve mismatch asserts |
| **C4** | **Eval harness** ⬜ | `src/recsys/evaluation/` | C3 | Full-catalog R/NDCG/MRR@K, coverage, Gini, bootstrap CIs, paired Wilcoxon. **Built before any model** |
| **C5** | **Data · stage 01** ⬜ | `src/recsys/data/` | C3 | Amazon + Steam adapters, shared protocol, games-only at prep, LOO **and** temporal split, day-zero holdout 🔴 |
| **C6** | **Embed · stage 02** ⬜ | `src/recsys/embed/` | C5 | Canonical short text (`title + genre + platform + 300 chars`), frozen encoder 🔴 |
| **C7** | **Quantize · stage 03** ⬜ | `src/recsys/quantize/` | C6, C4 | RQ-VAE + sweep (β × codebook × levels), k-means init, dead-code revival, codebook perplexity/Gini logging. **Selected on downstream NDCG** 🔴 |
| **C8** | **Baselines · stage 04** ⬜ | `src/recsys/models/` | C5, C4 | Popularity floor + capacity-matched item-ID SASRec 2×2 grid |
| **C9** | **Retrieval** ⬜ | `src/recsys/retrieval/` | C6 | FAISS `IndexFlatIP`, co-visitation, RRF fusion, LIGER-style dense re-rank |
| **C10** | **SID-LLM · stage 06** ⬜ | `src/recsys/sidllm/` | C7 | Sliding-window SFT data (no cap, ≥3 epochs), 5 tasks incl. intent + cold-start, trie, constrained beam search |
| **C11** | **Engine** ⬜ | `src/recsys/serving/engine.py` | C8–C10 | The real `RecommenderService`. **UI unchanged** — this is where the C0 abstraction gets tested |
| **C12** | **Explainer** ⬜ | `src/recsys/explain/` | C11 | Grounded LLM explainer + faithfulness judge + counterfactual sensitivity |
| **C13** | **RAG** ⬜ | `src/recsys/rag/` | C12 | Tier 1 evidence · Tier 2 live day-zero ingestion |
| **C14** | **Ablations + synthetic** ⬜ | `src/recsys/evaluation/ablations/` | C4–C11 | Semantic vs random hierarchical IDs · scaling curve · alignment sweep |

**Ordering rationale.** C4 before C5 is deliberate and is the most important sequencing
decision on this page: v1's headline numbers were sampled-negative Hit@10, and the eval
harness is what makes every later number trustworthy. Written after the models, it is
grading your own homework.

C1–C2 come first only because the UI is what makes the whole thing demonstrable, and the
stub makes that free. No modelling decision is blocked by it.

**A cost this ordering pays.** The UI runs on the synthetic stub all the way to C11. That
is a long time on a fake backend, and it means the first real evidence that the
`RecommenderService` abstraction generalises arrives late. Two mitigations: the stub's
`health()` warning is rendered by the UI so a synthetic run can never be mistaken for a
real one, and every invariant in `conformance.py` is written as an implementation-
independent statement, so passing it says something about the interface rather than about
the stub. It is still a real risk, recorded here rather than smoothed over.

---

## 2 · Where each UI page gets its data

Claim numbers below are the **spec's** C1–C7, not ladder rungs. The ladder is Cn in the
table above; the spec's claims are written as "claim C3" for clarity.

| page | Protocol method | backing rung | spec claim |
|---|---|---|---|
| Onboarding — genres (≤3) | `facets()`, `browse()` | C5 | — |
| Onboarding — pick games | `browse()`, `search_titles()` | C5 | — |
| **For You** — 3 lanes side by side | `sequential()` / `cold_start()` | C8, C10, C11 | claim C1, C4 |
| Evidence drawer per card | `explain()` | C12 | **claim C6** |
| **Chat** — intent + refine | `intent()`, `refine()` | C10 | **claim C5** |
| **Day-Zero** — name a 2026 game | `ingest_live_item()` | C13 | **claim C3** |
| Research console | `evaluation/` outputs | C4, C14 | claim C1, C2, C7 |
| Live accept rate | `accept_rates()` | C11 | spec §7 |
| Status / provenance | `health()` | C3 | — |

---

## 3 · Per-component definition of done

A rung is finished when **all five** hold:

1. Code lands under its own package with a `tests/` folder beside it.
2. `make check` is green (ruff + mypy + smoke tests).
3. Any `RecommenderService` implementation inherits `RecommenderServiceContract`.
4. `learning/<component>/NOTES.md` + `QUIZ.md` written (`/teach-component`).
5. A dated entry in `docs/CHANGELOG.md`.

---

## 4 · Scope boundary

**`app_v2/` is the repo root and the whole world.** Everything is built here from scratch.

The v1 tree (`../app/`, `../artifacts/`) is history: it was read once to verify the
problem statement's post-mortem (see the C0 changelog entry) and is never imported,
depended on, or benchmarked against. v2 supersedes v1; it does not extend it.

Raw corpora live in `app_v2/data/` — they are *inputs*, not v1 build products.
`../artifacts/` (17 GB, mostly the v1 chat adapter) stays where it is and is untouched.

## 5 · Open items

- [ ] `git init` in `app_v2/` — blocks `/resync` and the C3 provenance stamp
- [ ] Steam corpus — user downloading; required by C5 and by spec claims C1–C4
- [ ] `make` not installed on this machine (`sudo apt install make`); `CLAUDE.md` has the
      raw command line meanwhile
- [ ] Optional: 1.2 GB of orphaned `~orch` (torch 2.12.1) dirs in the venv's
      site-packages, left by an interrupted install. Safe to delete; real torch is 2.13.0
