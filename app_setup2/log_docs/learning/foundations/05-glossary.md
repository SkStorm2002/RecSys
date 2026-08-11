# 5 · Glossary

*Every term that appears in the docs, the spec, or the code. One or two lines each. Look
things up here rather than re-reading a whole document.*

---

## The domain

**Catalog** — the list of games. ~11,667, from Steam, after 5-core filtering.

**Sequence** — one user's interactions in chronological order. The thing we predict the
next element of. Steam's average is ~13 games per user.

**Interaction** — a user acquired a game (purchased / played / reviewed). It does **not**
observe whether anyone enjoyed it — the project says so explicitly in its non-claims.

**5-core filter** — drop users and items with fewer than 5 interactions, repeatedly until
stable. Standard preprocessing; removes noise you can't learn from.

**Cold start** — recommending with no history. Two kinds: **new user** (no library) and
**new item / day-zero item** (a game with zero training interactions).

**Long tail** — the mass of rarely-interacted items. Where recommenders earn their keep and
where they usually fail.

---

## Representations

**Embedding** — a list of numbers representing something. Ours are 384 numbers per game,
produced from its description text.

**Encoder** — the model that turns text into an embedding. Ours is `bge-small-en-v1.5`,
used off the shelf and **frozen**.

**Frozen** — weights never updated. Critical here: a frozen encoder + frozen codebooks are
what let a brand-new game get an address with no retraining.

**Semantic ID (SID)** — a game's 4-number address, e.g. `(12, 45, 200, 1)`. Derived from
meaning, so similar games share leading numbers. The project's central idea.

**Codebook** — a fixed list of 256 vectors. Quantizing means replacing a vector with the
index of its nearest codebook entry.

**RQ-VAE** — Residual Quantizing Variational Autoencoder. The learned machine that turns
384 numbers into 3 codes by repeatedly encoding the leftover error. See
[document 2](02-semantic-ids.md).

**β (beta) / commitment weight** — RQ-VAE knob balancing how hard the encoder is pulled
toward the codebook. `0.25` is the standard default.

**Residual** — the leftover after subtracting an approximation. Each RQ-VAE level encodes
the previous level's residual.

**Collision breaker / uniquifier** — the 4th code, a counter distinguishing two games that
landed on identical first three codes.

**Shared prefix depth** — how many leading codes two games have in common. A similarity
measure, and the basis of every explanation in this project.

**Codebook collapse** — failure mode where most codebook entries go unused. Flattens the
hierarchy and silently corrupts explanations. Signature: perplexity ≈ active codes ≪
codebook size, Gini > 0.85.

**Perplexity** (of a codebook) — roughly, how many entries are effectively in use. Low
perplexity relative to codebook size means collapse.

---

## Models

**Transformer** — the architecture behind both modern language models and SASRec. Its key
mechanism is attention.

**Attention** — lets a model learn how much each earlier element of a sequence should
influence the current prediction.

**SASRec** — Self-Attentive Sequential Recommendation. A transformer over item IDs. Our
**baseline**.

**Item-ID model** — any model giving each item its own learned vector. Costs O(N) to score
and cannot handle new items.

**SID-LLM** — our **primary** recommender. A language model (Qwen3) with SID codes added to
its vocabulary, generating the next game's address.

**TIGER** — the 2023 paper that introduced this approach. Our design follows its shape:
3 levels × 256 codebook + a tie-break code.

**LIGER** — the follow-up that found the two big weaknesses (loses to dense retrieval on
small benchmarks; ~0.0 cold-start recall) and fixed cold start by fusing in dense
similarity. Its fix is a planned component here.

**Popularity floor** — recommend the most-interacted-with games to everyone. The score to
beat before claiming anything.

**Lane** — one model producing one ranked top-10. We run three side by side.

**Dense retrieval** — the embedding + dot-product approach. "Dense" contrasts with sparse
keyword methods.

**Co-visitation** — "people who played X also played Y", counted from training sequences. A
cheap, strong behavioural signal.

**FAISS** — Facebook's similarity-search library. `IndexFlatIP` = exact brute-force search;
correct and fast enough below ~100k items.

**RRF (Reciprocal Rank Fusion)** — merges two ranked lists by summing `1/(k + rank)`.
Combines content and behavioural candidate sources.

---

## Generation

**Token** — the atomic unit a language model reads and writes. We add one new token per SID
code.

**Vocabulary** — the full set of tokens a model knows. We replace 11,667 item IDs with at
most **1,024** shared SID tokens (3 codebooks × 256, plus a tie-break counter).

**Autoregressive** — generating one token at a time, each conditioned on those before it.

**Trie** — a prefix tree holding every valid address. Used to mask impossible next-tokens
so the model can't emit an address for a game that doesn't exist.

**Constrained decoding** — the masking itself. Makes output validity 1.000 by construction.

**Beam search** — keep the best B partial sequences alive at each step instead of committing
to one. B=20 for us, yielding a genuine ranked top-20.

**Beam width (K)** — how many candidates to keep. Larger raises in-set recall but *lowers*
cold-start recall (dilution) — a real tradeoff in both directions.

**Sampling** — picking randomly from the probability distribution. Produces variety, **not
a ranking**. The previous build used this, which is why its chat lane could never appear in
a results table.

**LoRA / QLoRA** — cheap fine-tuning: freeze the big model, train small adapter matrices.
QLoRA adds 4-bit quantization so it fits a 6 GB GPU.

**SFT (Supervised Fine-Tuning)** — training on input→output examples. Our task in scope is
next-item. Intent-conditioned and cold-start tasks are Tier 2, deferred.

**Sliding windows** — generating a training example at *every* position of a sequence
rather than only the last. The source of the ~50× supervision increase over the previous
build, from identical data.

---

## Evaluation

**Recall@K** — fraction of test cases where the correct answer was in the top K.

**NDCG@K** — Recall with a position discount (`1/log₂(rank+1)`), normalized to 0–1. **The
headline metric.**

**MRR@K** — mean of `1/rank`. A harsher position discount.

**Hit@K** — same as Recall@K when there's exactly one correct answer.

**Full-catalog evaluation** — ranking against every item. **Mandatory here.**

**Sampled negatives** — ranking against a random subset instead. Proven inconsistent with
the real metric; banned in this project.

**Coverage** — fraction of the catalog that ever gets recommended to anyone.

**Gini** — inequality of the recommendation distribution. 0 = even, 1 = everything to one
item. High = popularity bias.

**Leave-one-out (LOO)** — split holding out each user's last interaction. Conventional, but
leaks future information across users.

**Temporal global split** — split at an absolute date. No leakage; the honest option.

**Bootstrap confidence interval** — resample per-user scores thousands of times to see
whether a difference is real or noise.

**Wilcoxon signed-rank** — paired significance test across per-user scores. Bar: p < 0.05.

**Ablation** — remove or swap one component and re-measure, to isolate what's actually
responsible. The decisive one here: semantic vs random hierarchical IDs.

**Capacity-matched** — comparing models with equal parameter counts, so a win can't be
explained by one simply being bigger. The previous build failed this.

**LLM-as-judge** — using a language model to score outputs. A useful proxy, not ground
truth; sensitive to judge model and prompt.

**Faithfulness** — fraction of claims in an explanation that are supported by the evidence
given to the explainer.

**Counterfactual sensitivity** — swap the evidence, regenerate: does the explanation change?
If not, it's a template. The sharpest test in the project.

---

## Architecture

**Stage** — one step of the pipeline (prep, embed, RQ-VAE, SASRec, SID-LLM, eval). Each has
its own folder under `src/gamerec/` and its own artifact directory.

**Artifact** — the files a stage produces. **The interface between stages is an artifact on
disk, not a Python object** — which is what lets a stage run on Kaggle and the next one run
on a laptop. See [`01_ARCHITECTURE.md`](../../01_ARCHITECTURE.md).

**Evidence payload** — the only information the explainer is allowed to see: the user's
library, the candidate's metadata, the shared SID prefix, and which lane surfaced it. Any
claim in an explanation not traceable to a field here is a failure, not a style problem.

**Provenance stamp / manifest** — a small JSON written beside every artifact recording git
SHA, config hash, seed, machine, wall time, and **the hashes of the inputs it consumed**.
That last field is what makes a stale artifact detectable when work moves between machines.

**Config hash** — a stable hash of the fully-resolved config. Two runs with the same hash
used the same settings; a differing hash explains a differing number.

**Train/serve drift** — when the serving app loads artifacts built by a different config
than it thinks. Prevented by comparing manifest hashes at load time.

**Smoke test** — a fast check that a thing basically works. Ours need no data, no GPU, and
run in about a second. This is what CI runs.

**Dataclass** — a Python class that's mostly just named fields.

**Frozen dataclass** — immutable after creation. Used for configs and evidence payloads, so
an audited explanation shows the payload it was actually generated from.

**Cascade** — when a change at an early stage invalidates everything downstream. Changing
the canonical text means re-embedding, re-quantizing, and re-training everything below.

---

## Terms from the previous build, kept for context

These appear in `DECISIONS.md`, and in the older docs on the `setup_1` branch. They describe
an approach this project **abandoned**, and are listed so those documents stay readable.

**Protocol** — Python's structural-typing mechanism: any class with the right methods
satisfies it, no inheritance needed. The previous build froze a 14-method
`RecommenderService` Protocol before any model existed, which is the specific decision that
stalled it.

**Stub** — a fake implementation used to build everything around it before the real thing
exists. The previous build's stub reached 646 lines and became the de-facto specification.

**Conformance suite** — one shared test suite every implementation must pass. Sound idea;
worthless when there is only one implementation and it's fake.
