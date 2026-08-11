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
- **notes**     Fresh start in `app_setup2/`. Scope, architecture, claims and decisions written
                before any code. Steam-only, claims re-tiered, artifacts on HF Hub. See
                `DECISIONS.md` for the four reasons the previous structure was abandoned.
