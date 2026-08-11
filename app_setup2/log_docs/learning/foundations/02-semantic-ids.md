# 2 · Semantic IDs — how a game becomes four numbers

*The central idea of the project. Worth reading slowly; everything else depends on it.*

---

## The pipeline in one line

```
game description  →  384 numbers  →  4 small integers
   (text)            (embedding)      (semantic ID)
```

Three steps. Let's take them one at a time.

---

## Step 1 · Text → 384 numbers (the embedding)

We take a short canonical description of the game:

```
title + genres + tags + first 300 characters of the description
```

*(The previous build used the full description — averaging 1,180 characters, of which 67.7%
got truncated away, and much of what survived was shipping boilerplate. The short canonical
form is the fix.)*

That text goes into a **text encoder** — a pre-trained model called `bge-small-en-v1.5`
that turns any sentence into 384 numbers. Its whole job is that sentences meaning similar
things come out as similar number-lists.

We don't train it. We use it off the shelf and **freeze** it — meaning its weights never
change. That matters later: freezing is what lets a brand-new game get an address without
retraining anything.

Result: every game is now a point in 384-dimensional space, and games described similarly
sit near each other.

**Why not stop here?** Because 384 numbers per game, times 14,624 games, is exactly the
"every item has its own vector" situation from [document 1](01-the-problem.md). Big, and no
shared structure to point at. We want something small, discrete, and *hierarchical*.

---

## Step 2 · 384 numbers → 4 small integers (RQ-VAE)

This is the part with the intimidating name. **RQ-VAE** = **R**esidual **Q**uantizing
**V**ariational **A**uto**e**ncoder. Take it apart:

### "Quantizing" — snapping to a fixed list

Imagine you have to describe any colour using only a 256-crayon box. Given a colour, you
pick the closest crayon. That's quantizing: replacing a continuous value with the nearest
entry from a fixed list.

The list is called a **codebook**. Ours has 256 entries, each a 384-number vector. Given a
game's embedding, we find the nearest codebook entry and write down its index — a number
from 0 to 255.

That's one number. But one crayon is a terrible approximation of a colour.

### "Residual" — encoding what's left over

So we do it again on the **error**.

```
level 0:  nearest entry in codebook 0 to the game vector      → index 12
          leftover₀ = game vector − codebook0[12]

level 1:  nearest entry in codebook 1 to leftover₀            → index 45
          leftover₁ = leftover₀ − codebook1[45]

level 2:  nearest entry in codebook 2 to leftover₁            → index 200
```

"Residual" just means *leftover*. Each level corrects the previous level's error, using its
own separate 256-entry codebook.

Now `(12, 45, 200)` reconstructs the original 384 numbers approximately. **Three numbers
instead of 384.**

The crayon analogy: first crayon gets you "roughly blue". Then you describe how your colour
differs from that crayon, using a second box — "a bit greener". Then a third — "slightly
darker". Three crayons, close match.

### "Variational Autoencoder" — the codebooks are *learned*

The 256 entries in each codebook aren't chosen by hand. A small neural network is trained
with one objective: **reconstruct the original embedding from the codes as accurately as
possible**. In doing so, it discovers which 256 "crayons" best cover the actual space of
game descriptions.

Two knobs live here, both set in [`configs/steam.yaml`](../../../configs/steam.yaml):

- **β (beta), the commitment weight** — balances two competing pulls. The encoder wants to
  produce vectors near the codebook; the codebook wants to move toward the vectors. β sets
  how hard the encoder is pulled. Too high and the encoder over-attaches to current codes
  and stops exploring; too low and its outputs outrun the codebook. `0.25` is the near
  universal default and our starting value. (The previous build used `0.5`.)
- **codebook size and number of levels** — we default to 3 levels × 256, following TIGER.
  If there's time for a sweep, the winner is picked by **downstream recommendation
  accuracy**, not by reconstruction error. That distinction matters: the config that
  reconstructs embeddings best is not necessarily the one that recommends best, and
  reconstruction is the easy thing to measure — which is exactly why it's the tempting
  wrong answer.

### The 4th number — breaking ties

Two different games can land on the exact same `(12, 45, 200)`. Fine for reconstruction,
fatal for us: the address stops being a unique identifier and we can't tell which game the
model meant.

So we append a **collision breaker** (also called the uniquifier): the first game to claim
`(12, 45, 200)` gets `0`, the second gets `1`, and so on.

```
(12, 45, 200, 0)   ← Blasphemous
(12, 45, 200, 1)   ← Hollow Knight
```

That's the fourth number, and why semantic IDs here are **4 tokens**: 3 learned levels plus
a counter.

---

## Step 3 · Why the leading numbers mean something

Here's the property everything else rests on.

Level 0 is chosen **first**, on the raw embedding, so it captures the **coarsest** structure
— the biggest, most obvious split in the data. Level 1 works on what's left over, so it
captures a finer distinction. Level 2, finer still.

That gives a **hierarchy**:

```
12·  ·  ·     ~2,000 games   "2D action-ish games"
12·45·  ·        ~37 games   "hand-drawn 2D exploration platformers"
12·45·200·        ~2 games   near-identical
```

So **how many leading numbers two games share is a measure of how similar they are**. We
call that the **shared prefix depth**. Sharing one number is a loose family resemblance;
sharing three means near-twins.

This single number is the load-bearing beam of the whole project:

- It's how the model organises the catalog.
- It's how a brand-new game finds its place — its address is computed from its description
  alone, and it lands next to genuinely similar games.
- **It's the reason we can explain a recommendation.** It becomes the `sid_relationship`
  field of the evidence payload the explainer is allowed to see:

  > *shares the first 2 codes (12·45) with Hollow Knight and Ori in your library — a
  > cluster of 37 hand-drawn 2D exploration platformers*

---

## The vocabulary shrink

Worth appreciating the scale of the compression:

- **14,624 items**, each otherwise needing its own learned embedding
- become at most **1,024 shared tokens** — 3 codebooks × 256 codes, plus a tie-break
  counter. The number actually used is lower, and gets measured at the RQ-VAE stage.

That's roughly 14× smaller here — and the previous build, on a 46,007-item catalog,
measured 793 tokens, a 58× compression. The ratio improves as the catalog grows, which is
the point.

More important than the ratio: a language model can *learn* a thousand tokens, each seen
thousands of times. It cannot meaningfully learn 14,624 arbitrary item IDs, most of which
it sees a handful of times.

---

## How the model uses them

The recommender is a small language model (Qwen3) with those SID codes **added to its
vocabulary** as new tokens — alongside the normal word tokens it already knows.

```
prompt:      history: <sid_12> <sid_45> <sid_200> <sid_1>  <sid_12> <sid_45> <sid_187> <sid_0>
generation:  <sid_12> <sid_45> <sid_203> <sid_2>
```

Two mechanisms make this produce a proper ranked list rather than one guess:

**A trie** (prefix tree) holding every valid address in the catalog. At each of the four
decode steps, we look at what the model has emitted so far and **mask out every token that
can't continue a real address** — set its probability to negative infinity. The model
therefore cannot hallucinate an address for a game that doesn't exist. This makes the
"valid output" rate exactly 1.000 by construction, not by training.

**Beam search.** Instead of committing to the single most likely token at each step, keep
the best 20 partial addresses alive, extend all of them, keep the best 20 again. After four
steps you have 20 complete valid addresses ranked by probability — **a genuine top-20
recommendation list**.

*(The previous build didn't do this. It used random sampling to produce 5 unranked guesses,
which is why its chat lane could never appear in a results table at all — sampling is not
ranking.)*

---

## What can go wrong

**Codebook collapse.** If the training goes badly, most of the 256 entries in a codebook
never get used — everything piles onto a handful. The hierarchy flattens: thousands of
games share a prefix, "similar" stops meaning anything, and every explanation cites the
same few titles. The explanation still *reads* fine, which is what makes it dangerous.

The defences, all built into the RQ-VAE stage: initialise codebooks with k-means clustering
rather than randomly; **revive dead codes** by resetting unused entries to real in-batch
vectors; and log utilisation per level every epoch. The published failure signature is
Level-0 perplexity ≈ number of active codes ≪ codebook size, with Gini > 0.85.

**Tie-breaker exhaustion.** If too many games crowd onto one `(l0, l1, l2)` prefix, the
counter runs out of room. A live risk when day-zero games arrive on already-crowded
prefixes, so per-prefix collision counts get monitored.

**Drift.** The codebooks are frozen after training. Games released two years later may
describe themselves in ways the encoder and codebooks never saw. They'll still get an
address, but a worse one. Monitored, and eventually a reason to retrain the quantizer.

---

**Next:** [The lanes](03-the-lanes.md) — what we compare against, and why.
