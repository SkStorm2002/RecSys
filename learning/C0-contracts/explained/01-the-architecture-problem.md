# C0 explained · 1 — Why this component exists at all

*Prerequisite: [foundations/01-the-problem.md](../../foundations/01-the-problem.md). If
terms like "lane" or "semantic ID" are unfamiliar, read the foundations first.*

---

## The one-sentence version

C0 contains **no recommendation logic whatsoever**. It defines the *shape of the plug* that
every future component has to fit, so that the app can be built before the models exist and
doesn't have to be rebuilt when they arrive.

---

## The problem, told as what actually happened in v1

v1's code had this dependency chain:

```
main.py  (the Streamlit page)
   └── imports  recommender.build_engine()
          └── imports  chat.py, ranking.py, retrieval.py
                 └── loads  sasrec_item.pt, sasrec_semantic.pt, rqvae.pt,
                            embeddings.npy, sid_llm_lora/  (17 GB)
```

Read it as an arrow: *the page depends on the engine, which depends on the checkpoints.*

Three consequences followed, and all three actually bit:

**You couldn't touch the UI without the full artifact tree.** Change a button label, and
you still need embeddings.npy (69 MB), both SASRec checkpoints, and the 17 GB chat adapter
present on disk — or the import fails. There is no such thing as "just run the UI".

**Every model change rippled upward.** When the chat lane's return shape changed, `main.py`
changed. `main.py` reached 427 lines and became the place where everything met.

**Nothing could be tested cheaply.** There's no way to run a test on a CI machine, because
a CI machine has no GPU and no 17 GB of checkpoints.

None of this was carelessness — it's the shape a research repo takes by default, because
each piece is written when it's needed and imports what it needs.

---

## The fix, in one picture

The problem is the *direction* of the arrows. Everything points at the concrete things.

**Before:**

```
UI ──────▶ Engine ──────▶ checkpoints
```

**After:**

```
UI ──────▶ ┌─────────────────┐ ◀────── StubService   (fake, exists today)
           │  the plug shape │
Eval ────▶ └─────────────────┘ ◀────── Engine        (real, C11)
```

Both sides now point at a description that neither of them owns. The UI depends on the
*shape*, not on any particular implementation. The engine implements the shape without
knowing who's calling it.

The formal name is **dependency inversion**: the high-level thing (the UI) no longer
depends on the low-level things (the models); both depend on an abstraction in between.

---

## The plug analogy, and where it stops being cute

A wall socket. Your kettle doesn't depend on the power station and the power station
doesn't depend on your kettle — both depend on the socket standard. You can replace either
end without touching the other.

`RecommenderService` in [service.py](../../../src/recsys/contracts/service.py) is that
standard. It's a list of ten things a recommender must be able to do:

```python
def cold_start(genres, ...)   -> RecResponse    # no history yet
def sequential(history, ...)  -> RecResponse    # continue the sequence
def intent(text, ...)         -> RecResponse    # free text
def refine(text, previous)    -> RecResponse    # "shorter", "more co-op"
def explain(item, history)    -> Explanation    # the why
def facets()                  -> Facets         # genre list for onboarding
def browse(...)               -> list[RecItem]  # the pick-your-games grid
def search_titles(query)      -> list[RecItem]  # find a game by name
def item(idx)                 -> RecItem        # look one up
def ingest_live_item(title)   -> RecItem        # the day-zero demo
def health()                  -> ServiceHealth  # what's loaded, what's broken
def log_feedback(event)       -> None           # 👍/👎
def accept_rates()            -> dict           # live per-lane accept rate
```

Notice these aren't invented. Every one maps to something the problem statement already
says the product does — the three entry points from §2, the refinement and live ingestion
from §7, the explanation from §6. It's a transcription of requirements, not a guess about
the future.

**Where the analogy stops.** A wall socket is enforced by physics — the wrong plug won't
fit. In Python nothing stops you writing a class that *claims* to be a recommender but
misbehaves. That gap is exactly what [file 3, the conformance suite](02-code-walkthrough.md#conformancepy)
exists to close, and it's why a Protocol on its own isn't enough.

---

## What this buys, concretely

**The UI gets built now.** Today, before a single model has been trained. It runs against
the synthetic `StubService`, and when the real engine arrives at C11 it slots in
underneath — the UI never learns the difference.

**Tests run on a laptop in one second.** Our 46 smoke tests need no data, no GPU, no
checkpoints. That's why CI is possible at all.

**The ablations become trivial.** The research contribution is a grid of comparisons:
semantic vs random IDs, trie on/off, fusion on/off, four RQ-VAE configurations. With the
seam, each of those is *"construct a different service object"*. Without it, each is a
branch of the app. That difference decides whether the ablation grid actually gets run or
gets quietly dropped when time runs short.

**The failure surface is small.** When a recommendation looks wrong, it's either in the
service or in the rendering — and the service can be exercised without a browser.

---

## What it costs, honestly

**More files to read.** Understanding "how a recommendation reaches the screen" now
involves the Protocol, an implementation, and the UI, rather than one function.

**A wide interface.** Thirteen methods means every backend implements all thirteen. Fine at
two backends; it would be a burden at ten.

**The payoff is deferred.** This is the real one. Because everything is built from scratch
in `app_v2/`, there's no intermediate backend between the stub and the real engine. The
first genuine proof that the plug shape is *correct* arrives at **C11** — with the whole app
already sitting on top of it.

If the Protocol turns out to need changing then, we pay that cost at the worst moment,
which is precisely the situation the seam was meant to prevent. It's a real risk, taken
knowingly, and it's recorded in the changelog rather than glossed over.

What limits the damage: every rule in the conformance suite is written as a statement about
*any* recommender ("never recommend a game the user already owns", "ranks must be 1..n"),
not about the stub's particular behaviour. So passing it says something about the interface
rather than about the fake data behind it.

---

## Why this had to be first

Because it's the only thing that, if wrong, forces a rewrite of everything else.

If the RQ-VAE config is wrong, we retrain the RQ-VAE. If the eval harness has a bug, we fix
the harness and re-run. But if the *interface* is wrong, every component built against it
is wrong too — and the later that's discovered, the more there is to redo.

So it's built first, deliberately small, and pinned in place by a test suite.

---

**Next:** [The code, file by file](02-code-walkthrough.md).
