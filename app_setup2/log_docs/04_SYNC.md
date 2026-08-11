# 04 · Moving artifacts between machines

*The runbook. Open this when you are switching machines, or at hour 11 of a Kaggle session.*

**Last updated:** 2026-08-12

---

## The one-minute version

```bash
python scripts/sync.py status          # what is here vs what is there
python scripts/sync.py push 01_prep    # upload one stage
python scripts/sync.py pull --all      # download everything
python scripts/sync.py verify --all    # re-hash local files, no network
```

**Run `status` before `push`.** It downloads one small JSON per stage and it is the only thing
between you and overwriting a finished Kaggle training run with a stale local copy.

---

## Why this exists

Three machines, and none of them keeps state:

| machine | does | the problem |
|---|---|---|
| **Kaggle** T4/P100 | all training | `/kaggle/working` is **wiped at session end** |
| **NVIDIA laptop** 36 GB / 6 GB VRAM | inference, UI, demos | needs weights it never trained |
| **M2 Mac** 8 GB | prep, evaluation, docs | produces the inputs everything else needs |

Artifacts live in a **private Hugging Face Hub dataset repo**. Nothing large ever enters git.

> **Why HF Hub and not something else.** It is free, versioned, reachable identically from all
> three machines, and needs one token. Git LFS pollutes the repo and costs money at model-weight
> size; Kaggle Datasets is native on Kaggle and clumsy everywhere else; Drive has no versioning
> semantics and awkward auth on Kaggle. Recorded in [`DECISIONS.md`](DECISIONS.md) with its
> reversal trigger.

---

## One-time setup

### 1 · Create the repo

Once, from any machine. It must be a **dataset** repo, and private:

```bash
huggingface-cli repo create gamerec-artifacts --type dataset --private
```

### 2 · Tell the code where it is

```bash
export GAMEREC_HUB_REPO=<your-username>/gamerec-artifacts
```

Or just `export HF_USERNAME=<your-username>` — the repo name defaults to `gamerec-artifacts`.

Put it in your shell profile so you do not do this twice.

### 3 · Credentials

Two paths, because the machines differ:

| machine | how |
|---|---|
| Mac / laptop | `huggingface-cli login` — caches a token the code finds automatically |
| **Kaggle** | Add-ons → Secrets → add `HF_TOKEN`, then load it into the environment (below) |

```python
# first cell of the Kaggle notebook
import os
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["GAMEREC_HUB_REPO"] = "<your-username>/gamerec-artifacts"
```

`HF_TOKEN` wins over a cached login when both are present.

**The token needs write access.** A read token pushes nothing and the error arrives at the end of
the upload, not the start.

---

## The commands

### `status` — always run this first

```
     stage      local                              remote                             note
     ---------- ---------------------------------- ---------------------------------- ------
  ok 01_prep    5d37b251 4a6f978* 2026-08-11 local 5d37b251 4a6f978* 2026-08-11 local
  !! 04_sasrec  —                                  91ac02de 4a6f978  2026-08-12 kaggle remote only — not pulled
  !! 06_eval    a12f0b3c 4a6f978* 2026-08-12 local —                                   local only — not pushed

  columns: config-hash git-sha(*=dirty) date machine
```

| flag | means |
|---|---|
| `ok` | local and remote agree on config hash **and** file hashes |
| `!!` | one side is missing, or they differ — look before you push |
| `XX` | **the local copy is corrupt** — it does not match its own manifest |

Exit code is `1` if anything is corrupt, so it works in a script.

### `push` / `pull`

```bash
python scripts/sync.py push 01_prep 06_eval     # named stages
python scripts/sync.py push --all               # every local stage
python scripts/sync.py pull --all --force       # overwrite what is here
python scripts/sync.py push --all --dry-run     # say what would move
```

`pull` **skips stages that already exist** unless you pass `--force`. That is deliberate: the
common mistake is pulling over work you have not pushed yet.

### `verify` — no network

```bash
python scripts/sync.py verify --all
```

Re-hashes every local file against its manifest. Use it when something feels wrong, or before a
long training run that will consume an artifact you last touched a week ago.

---

## What verification actually catches

This is the reason the tool exists rather than `scp`. **Every transfer is hash-checked**, and
three distinct failures are caught:

| failure | how it would otherwise show up |
|---|---|
| **truncated file** | a half-written `sequences.parquet` **loads fine in pandas**. You train on it. The metric is wrong and nothing points at the cause. |
| **missing file** | a partial download. The next stage crashes somewhere unrelated, hours later. |
| **unrecorded file** | something you edited by hand. It will not survive a round-trip, so it is not real. |

```
$ python scripts/sync.py verify 06_eval
  XX 06_eval
       corrupt: per_user.parquet (hash differs from the manifest)
```

**`push` refuses a corrupt artifact before contacting the network.** Publishing one would be worse
than losing it: every consumer checks input hashes against that manifest, so the corruption would
be invisible until a number came out wrong.

**`pull` deletes the directory if verification fails.** A half-written artifact that looks complete
is more dangerous than no artifact at all.

Both checks can be waived with `--no-verify`. There is no good reason to, which is why it is a
flag and not a default.

---

## Typical sessions

**Mac → Kaggle (start training)**
```bash
# Mac
python scripts/sync.py status
python scripts/sync.py push 01_prep

# Kaggle, first cell — see §3 above for the secret
!git clone <repo> && cd app_setup2 && pip install -e .
!python scripts/sync.py pull 01_prep
```

**Kaggle → everywhere (before the session dies)**
```bash
# Kaggle, WITH TIME TO SPARE. /kaggle/working does not survive the session.
!python scripts/sync.py push 04_sasrec
```

**Laptop (serve what Kaggle made)**
```bash
python scripts/sync.py pull --all
python scripts/sync.py verify --all
```

---

## When two machines disagree

There is no locking. `push` overwrites the remote copy of that stage.

The guard is `status`: it shows both manifests side by side — config hash, git SHA, date, machine
— so a disagreement is visible *before* you overwrite anything. Look at the `!!` rows and decide.

**The subtler hazard is a stale input.** If you re-prep on the Mac and push a new `01_prep`, the
`04_sasrec` sitting on the hub was trained against the *old* one. Nothing about the push notices.

What catches it is `manifest.json`'s `inputs` field: `04_sasrec` records the hash of the
`01_prep` it consumed, and `manifest.check_inputs` raises `StaleArtifactError` when a consumer
finds a mismatch. That is the whole reason input hashes are recorded — see
[`01_ARCHITECTURE.md`](01_ARCHITECTURE.md) §3.

---

## Size

| | now | expected |
|---|---|---|
| `01_prep` | 15 MB | — |
| `06_eval` | 2 MB | grows with lanes |
| `02_embed` | — | ~22 MB (14,624 × 384 float32) |
| `05_sidllm` | — | ~50–150 MB (LoRA adapter + trie) |

A few hundred MB in total. Comfortably inside HF's free tier. Files over 10 MB go to LFS
automatically in a dataset repo — no action needed.

---

## If something goes wrong

| symptom | cause |
|---|---|
| `set GAMEREC_HUB_REPO ... or HF_USERNAME` | step 2 of setup was skipped |
| `no Hugging Face credentials` | step 3 — `huggingface-cli login`, or the Kaggle secret |
| `could not list <repo>: 404` | the repo does not exist, or the token cannot see it |
| `nothing to push: <path> does not exist` | wrong machine, or the stage never ran |
| `refusing to push — does not match its manifest` | re-run the stage; do not use `--no-verify` to get past it |
| `pulled X but it failed verification, so it was deleted` | retry; if it persists the remote copy is bad |
