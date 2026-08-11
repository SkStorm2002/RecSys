# Run log

*Append-only. One entry per run that produced an artifact or a number. Newest at the bottom, so the
file reads chronologically.*

**Why this file exists.** Work moves between three machines (Kaggle, the NVIDIA laptop, the M2) and
sessions get switched mid-project. This is the only place that records what was actually run, where,
and what came out of it. Every artifact also carries a `manifest.json` with its input hashes — this
file is the human-readable index over those.

---

## How to write an entry

Copy the block. Fill every field. If a field doesn't apply, write `—`; don't delete the line.

```markdown
### YYYY-MM-DD · <stage> · <machine>

- **git**       <sha> (clean|dirty)
- **config**    configs/<file>.yaml · hash <sha1[:8]>
- **inputs**    <stage>@<hash[:8]>, ...
- **outputs**   artifacts/steam/<stage>/  → pushed to HF? yes|no
- **wall**      <duration>
- **result**    <the numbers, or "artifact only">
- **notes**     <anything that surprised you; anything that would waste an hour next time>
```

**Record failed and abandoned runs too.** A run that OOM'd at batch size 64 is information; deleting
it means paying for that discovery twice.

---

## Entries

### 2026-08-11 · phase 0 scaffold · mac

- **git**       — (pre-commit)
- **config**    —
- **inputs**    —
- **outputs**   `log_docs/`, `src/gamerec/core/`, `configs/steam.yaml`, scaffold files
- **wall**      —
- **result**    artifact only — no data, no models yet
- **notes**     Fresh start. Scope, architecture, claims and decisions written before any
                code. Steam-only, claims re-tiered, artifacts on HF Hub. See `DECISIONS.md`
                for the four reasons the previous structure was abandoned.

### 2026-08-11 · 01_prep (discovery) · mac

- **git**       4a6f978 (dirty)
- **config**    configs/steam.yaml with `expect_items`/`expect_sequences` set to `null`
- **inputs**    raw corpus: games@8daefbe1, metadata@0341aebe, reviews@e8396e4a, users@f0e4c3cc
- **outputs**   `artifacts/steam/01_prep/` → pushed to HF? no
- **wall**      21 s (page cache warm from earlier full-file scans; ~3 min cold)
- **result**    158,685 sequences · 14,624 items · 1,845,111 interactions · mean len 11.63
- **notes**     Bootstrap run. The expectations have to come *from* the stage, so this run
                discovered them and they were written back into the config. Numbers landed
                within 0.2% of the pre-run estimate.

### 2026-08-11 · 01_prep · mac

- **git**       4a6f978 (dirty)
- **config**    configs/steam.yaml · hash `sha1:5d37b251`
- **inputs**    raw corpus: games@8daefbe1, metadata@0341aebe, reviews@e8396e4a, users@f0e4c3cc
- **outputs**   `artifacts/steam/01_prep/` (14 MB) → pushed to HF? no
- **wall**      21 s
- **result**    **158,685 sequences · 14,624 items · 1,845,111 interactions · mean len 11.63**
                (median 8, p95 30, max 1,131) · item-popularity Gini 0.822 ·
                dates 2010-10-15 → 2022-12-31 · temporal cutoff 2022-07-10 (47% of users
                have a test row) · k-core converged in **4** iterations ·
                **400 day-zero items, 0 training interactions in both splits**,
                7,854 LOO eval rows / 6,317 temporal · band medians 6 · 10 · 21 · 76 ·
                release window 2021-08-18 → 2023-05-26
- **notes**     Four things worth an hour each next time.
                (1) `recommendations.csv` is sorted by **`review_id`**, not by user or app —
                verified across all 41.15 M rows.
                (2) **Consecutive dedupe removed 1 row out of 1.9 M.** Steam allows one review
                per user per game, so the rule is inert on this corpus. Implemented and tested
                anyway; do not assume it did work.
                (3) **`users.csv.reviews` exactly reproduces the per-user interaction counts**
                (sums to 41,154,794; `>=5` gives 1,910,831 either way), so eligibility costs a
                193 MB read instead of a 2 GB one.
                (4) 1,975 items have reviews predating `date_release` (Early Access), 393 of
                them in the day-zero candidate pool. Recorded, not fixed — a genuinely new game
                has a release date, not a first-interaction date.

                Also: the `--dry-run 5000` day-zero window spanned 1997–2023, which looked like
                a broken recency filter. It was not — at that scale the catalog is 1,978 items
                and the pool is 2,000, so "newest 2,000" was everything. A pool covering the
                whole catalog now warns, because it silently turns "newest" into "any".

                Corpus is the Kaggle dump, not Kang & McAuley. Two doc claims died with the
                swap: 441 free-text community tags rather than 22 curated genres, and measured
                mean sequence length 11.6 rather than ~13. Both corrected in `DECISIONS.md`.

### 2026-08-12 · 06_eval (instrument check) · mac

- **git**       4a6f978 (dirty)
- **config**    configs/steam.yaml · hash `sha1:5d37b251`
- **inputs**    01_prep@`sha1:` dir hash (recorded in the manifest)
- **outputs**   `artifacts/steam/06_eval/` (3.3 MB) → pushed to HF? no
- **wall**      ~7 min (233,213 rankings; the random lane draws a full score vector per user)
- **result**    **No model evaluated — this is a ruler check, not a results table.**

                | split | lane | NDCG@10 | Recall@10 | coverage |
                |---|---|---|---|---|
                | loo | oracle | **1.00000** | 1.00000 | 0.602 |
                | loo | random | 0.00027 | 0.00061 | 1.000 |
                | temporal | oracle | **1.00000** | 0.99312 | 0.572 |
                | temporal | random | 0.00041 | 0.00067 | 1.000 |

                158,685 LOO users / 158,685 targets · 74,528 temporal users / 183,783 targets.
- **notes**     Both instruments read what arithmetic says they must, so the harness is
                trustworthy before a model touches it.

                **Oracle = 1.00000 NDCG on both splits** — the sharp check, because NDCG
                divides by the ideal ranking and getting that wrong for multi-target users is
                the easiest way to misreport the temporal column.

                **Oracle Recall@10 = 0.99312 on temporal, and that is correct, not a miss.**
                A user with more than 10 targets cannot fit them in a top-10. The gap between
                NDCG 1.000 and Recall 0.993 *is* the ceiling effect, measured.

                **Random Recall@10 = 0.00061 (loo) / 0.00067 (temporal) vs an analytic floor
                of 10/14,624 = 0.000684.** ~97 hits observed where ~108 were expected across
                158,685 users; Poisson sd ≈ 10, so within 1.1σ. This is also the literal
                random floor the day-zero claim is killed at, now measured rather than assumed.
                Random coverage 1.000 and mean-pop-rank 0.500 are further sanity signals.

                **Two bugs the instruments caught, both of which produced plausible numbers:**
                (1) `max_seq_len` filtered on `rev_position`, which counts from the end of the
                *full* sequence including test rows — so histories were truncated one item too
                short on LOO and by a per-user-varying amount on temporal.
                (2) The oracle placed only *one* target at rank 1, reading NDCG **0.724** on
                temporal. 0.724 looks like a strong model result rather than a broken ruler,
                and the single-target fixture could never have caught it.

                scipy moved from the `[ml]` extra to base deps — the paired Wilcoxon is
                load-bearing for "no claimed win without p < 0.05" and is the wrong thing to
                hand-roll. Smoke tests still run without torch.
