# Changelog

Dated entries, newest first. Required by `CLAUDE.md` whenever the spec, the build notes,
or a component changes. `/resync` reads this to detect drift.

---

## 2026-08-06 — C1 · UI shell + design system

A running Streamlit app with no model behind it. `streamlit run ui/app.py` (or
`make ui-stub`) boots against `StubService` and will boot against the trained engine at
C11 with no UI edit.

**Added**

- `ui/theme.py` — design tokens as CSS variables, light and dark. Lane accent defined once
  and read everywhere.
- `ui/components/` — `html` (escaping), `chips`, `cards`, `lanes`, `panels`. Each splits
  into a pure `*_html()` builder and a thin Streamlit wrapper.
- `ui/state.py` — `AppState`, a typed view over a `MutableMapping`, plus the `Stage` enum
  C2 needs.
- `ui/backend.py` — the only module in the UI naming a concrete `RecommenderService`,
  selected by `RECSYS_BACKEND`.
- `ui/shell.py`, `ui/app.py` (`st.navigation`), `ui/pages/preview.py`, `.streamlit/config.toml`.
- 62 UI tests, of which 55 need no Streamlit runtime.

**Decisions**

- **Pure builder / render wrapper split.** All logic — escaping, truncation, chip ordering,
  overflow counting, lane disagreement — lives in pure functions, which is what makes a
  Streamlit UI genuinely unit-testable rather than screenshot-and-hope.
- **Lane colour is semantic**, and the **card carries it**, not the column — so a card
  stays attributable when lifted into an evidence drawer or chat reply.
- **Cache invalidation is structural.** Every `AppState` mutator calls `_invalidate()`; a
  parametrised test walks all six. The inverse is tested too — a 👎 must *not* invalidate.
  `state.library` returns a copy so bypassing the mutator fails loudly.
- **Lane disagreement is computed, not implied.** `exclusive_items()` and
  `pairwise_overlap()` turn three columns from a layout into an observation; two lanes at
  Jaccard 1.0 raise a banner. Pure functions, reused by the research console later.
- **mypy now covers `ui/`** (non-strict), `tests/` excluded.

**Fixed during the build**

The preview page originally seeded a library unconditionally so it looked fuller — which
made the empty state, the state every real user starts in and the whole of claim C4, the
one thing the page could not show. Replaced with a Seed/Empty toggle; two tests pin the
empty case, including that conditioned lanes report *why* they are unavailable rather than
rendering as empty columns.

**Verified:** 109 tests · ruff clean · mypy clean · real server boots to HTTP 200.

---

## 2026-08-06 — Scope · `app_v2/` is the root

**Decision.** Everything is built inside `app_v2/`, from scratch. The v1 tree (`../app/`,
`../artifacts/`) is history — read once to verify this spec's post-mortem, never imported,
depended on, or benchmarked against. v2 supersedes v1; it does not extend it.

**Consequences**

- **Dropped the v1 artifact adapter** (was ladder C2). Its two jobs were giving the UI real
  data early — the stub covers that — and acting as a v1→v2 regression baseline, which is
  moot once v1 is not a comparison arm. Ladder renumbered: the real `Engine` moves from
  C12 to **C11**.
- **Accepted cost, recorded not smoothed over:** the UI now runs on the synthetic stub all
  the way to C11, so the first real evidence that the `RecommenderService` abstraction
  generalises arrives late. Mitigated by rendering the stub's `health()` warning in the UI
  and by keeping every conformance invariant implementation-independent.
- **Moved** `../data/*.jsonl.gz` (875 MB Amazon) → `app_v2/data/`. Raw corpora are inputs,
  not v1 build products, and re-downloading would be waste. This makes v1's pipeline
  non-runnable, which is intended.
- **CI**: removed `working-directory: app_v2` — the workflow now assumes the repo root.
- **Added `requirements.txt`.** The dev venv (`../vevn_recsys`, carried from v1 with
  torch 2.13.0+cu130) sits outside the repo, so this file is the only description of how a
  fresh clone rebuilds the environment. Deliberately unpinned; a hash-stamped lock lands
  with C3, where it has a `manifest.json` to be recorded in.

**Open:** Steam corpus still to download. `git init` still to run.

---

## 2026-08-06 — C0 · Contracts + scaffold

**Added**

- `src/recsys/contracts/` — the seam. `RecommenderService` Protocol, `RecItem` /
  `LaneResult` / `RecResponse`, and the executable evidence contract from spec §6.
- `src/recsys/contracts/conformance.py` — one inherited test suite every backend must
  pass, including a test that fails any backend whose `intent()` ignores the user's text
  (the v1 defect this spec supersedes).
- `src/recsys/serving/stub.py` — synthetic `RecommenderService` with genre-clustered
  semantic IDs, so the UI can be built and tested before stages 01–06 exist.
- Scaffold: `pyproject.toml` (ruff + mypy + pytest), `.pre-commit-config.yaml`,
  `.github/workflows/ci.yml`, `Makefile`, `.gitignore`.
- `docs/COMPONENT_MAP.md` — the C0–C15 build ladder.

**Decisions**

- **Contract-first, UI-second.** The UI codes against the Protocol, never a model, so it
  is written once and does not change as stages land.
- **Tests live inside each component package** (`src/recsys/<c>/tests/`) rather than in a
  top-level mirror tree, so a component is never separable from its smoke test.
- **Evidence rule R2 is conditional, not absolute.** Spec §6 says an explanation must name
  which library item drove the recommendation. Enforcing that unconditionally would force
  the popularity floor — which is popular for *everyone* — to manufacture a personal
  reason, i.e. exactly the template R2 exists to ban. Implemented as
  `EvidencePayload.is_personalized`: the explainer may name a driver only when it is True,
  and must when it is. `violations()` catches internally inconsistent payloads (a claimed
  prefix depth with no named driver, a named driver with depth 0, a cited game not in the
  library).
- **mypy strict on `recsys.contracts` only.** A type error in the seam propagates
  everywhere; strict typing across training code is friction with little payoff.
- **Full-catalog evaluation only** (Krichene–Rendle) — no sampled metrics anywhere,
  carried into `RecResponse.candidates_considered` semantics.

**Verified against v1**

Read the v1 source to confirm the spec's post-mortem rather than trusting it:
`recommender.py:150` confirms the chat lane discarded the user's message;
`config.py:123` confirms baseline (d=64, L=2) vs semantic (d=256, L=4) was
capacity-confounded; `artifacts/06_chat/results_chat.json` confirms
`exact_all4_acc = 0.015`; `config.py:177` confirms `GAMES_ONLY` was a serving-time flag
while all 46,007 items went into the embeddings, RQ-VAE and both rankers.

**Status:** `make check` green — 46 tests, ruff clean, mypy clean.

**Open**

- Repo is not under git yet — blocks `/resync` and the `manifest.json` provenance stamp.
- Steam corpus not downloaded; required by C6 and by claims C1–C4.
