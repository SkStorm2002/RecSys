# C0 explained · 2 — The code, file by file

*What each file is for, in the order they make sense to read.*

```
src/recsys/
├── contracts/                 ← the plug shape. Depends on NOTHING.
│   ├── enums.py               closed lists of allowed values
│   ├── evidence.py            the "why" data + its rules
│   ├── results.py             what a recommender hands back
│   ├── service.py             the Protocol — the plug shape itself
│   ├── conformance.py         the safety test every backend must pass
│   └── tests/                 tests for the rules in evidence.py
└── serving/
    ├── stub.py                a fake recommender, so the UI can be built now
    └── tests/                 stub-specific tests + the inherited suite
```

Plus the scaffold: `pyproject.toml`, `.pre-commit-config.yaml`, CI, `Makefile`, `.gitignore`.

---

## `enums.py` — the closed lists

An **enum** is a fixed set of allowed values. Instead of writing `"sid_llm"` as a bare
string all over the codebase, there's exactly one place it's defined:

```python
class LaneId(StrEnum):
    SID_LLM = "sid_llm"
    SASREC = "sasrec"
    POPULARITY = "popularity"
    RETRIEVAL = "retrieval"
```

**Why bother.** With bare strings, typing `"sid_lmm"` somewhere gives you an empty column
in a results table three hours into a run, with no error. With an enum, `LaneId.SID_LMM`
crashes immediately at import. The bug moves from *silent and late* to *loud and instant*.

`StrEnum` (Python 3.11+) means these still behave as strings for printing and JSON, so
you get the safety without ceremony.

Each lane also carries its own display text:

```python
LaneId.SID_LLM.label  # "SID-LLM (primary)"
LaneId.SID_LLM.blurb  # "trie-constrained beam search over 4 semantic-ID tokens"
```

That lives here rather than in the UI on purpose — the blurb is a *claim about the
mechanism*, and a reviewer should be able to check it against the code that implements it.
Splitting the label from the mechanism is how UIs end up describing something the backend
stopped doing two months ago.

Four enums in the file: `Dataset` (amazon / steam), `Flow` (the three entry points),
`LaneId`, and `Verdict` (accept / reject).

---

## `results.py` — what comes back

Three types, nested:

```
RecResponse                    one answer to one user action
 ├── flow, dataset, source, query
 ├── candidates_considered, retrieval_ms
 └── lanes: tuple of LaneResult
              ├── lane: LaneId
              ├── latency_ms
              ├── unavailable_reason
              └── items: tuple of RecItem
                           ├── idx, item_id, title, score, rank
                           ├── sid, genre, platform, popularity
                           ├── is_day_zero
                           ├── evidence     ← the audit trail
                           └── explanation  ← the "why"
```

Four decisions worth explaining.

**Lanes are parallel inside one response, not separate calls.** The product screen and the
results table in the spec are the *same comparison*. Because each `LaneResult` carries its
own items *and* its own measured latency, the UI physically cannot show one lane's timing
next to another lane's items — they aren't separable.

**Both `idx` and `item_id`.** `idx` is the row number in the catalog — fast, used
internally. `item_id` is the dataset's own identifier (an Amazon ASIN, a Steam appid).
Feedback logs record `item_id`, because row numbers change every time the catalog is
re-filtered, and a log that becomes meaningless after a rebuild is worthless.

**`unavailable_reason` instead of just omitting the lane.** If the SID-LLM checkpoint is
missing, the lane comes back with `items = ()` and a reason string. Omitting it would make
"the model isn't loaded" look identical to "the model returned nothing" — one is a config
problem, the other is a result.

**`candidates_considered` means different things per lane, on purpose.** For SASRec it's
the catalog size (it scored everything). For SID-LLM it's the beam width (it enumerated
nothing). That asymmetry **is claim C2**. Normalising it would erase the thing being
measured.

Also here: `Facets` (the genre list for onboarding, with the spec's cap of 3 picks),
`ServiceHealth` and `ArtifactStamp` (what's loaded, what's broken, config hash, git SHA),
and `FeedbackEvent`.

---

## `evidence.py` — the "why" data

The biggest file, and the one that carries the project's actual point. It gets
[its own document](03-the-evidence-contract.md).

Short version: it defines the *only* information an explainer is allowed to see, and turns
the spec's three prose rules about explanations into methods you can run a test against.

---

## `service.py` — the Protocol

The plug shape itself. About 100 lines, almost all docstring — it's a specification, and
the specification is the deliverable.

```python
@runtime_checkable
class RecommenderService(Protocol):
    def cold_start(self, genres, platforms=(), k=10, lanes=None) -> RecResponse: ...
    def sequential(self, history, k=10, lanes=None) -> RecResponse: ...

    ...
```

The `...` is literal Python — a body that does nothing. This file never runs; it describes.

**Protocol vs the alternative.** The traditional way is an abstract base class, where every
implementation must inherit: `class StubService(RecommenderService)`. A `Protocol` uses
**structural typing** instead — if a class has the right methods, it satisfies the Protocol.
No inheritance, no import.

"Structural" as in: judged by shape, not by declaration. The old joke — if it walks like a
duck and quacks like a duck, it's a duck. An abstract base class demands a birth
certificate; a Protocol watches it walk.

Why that matters here: components that have no other reason to know the serving layer exists
don't have to import it just to satisfy a type checker.

The cost: Python won't stop you writing a broken implementation. Which is why the next file
exists.

---

## `conformance.py` — the shared safety test

**The most valuable file in C0**, and the least obvious.

A Protocol says "you must have a method called `intent`". It cannot say "and that method
must actually *read* its text argument". So a backend can satisfy the Protocol perfectly and
still be broken — which is precisely what happened in v1: `SidLlmChat.reply()` accepted the
user's message and threw it away. The app looked like it worked.

`conformance.py` is one pytest class encoding every rule that must hold for *any*
recommender. Each backend inherits it in three lines:

```python
class TestStubConformance(RecommenderServiceContract):
    @pytest.fixture
    def service(self):
        return StubService()
```

That's it — the stub now runs all ~15 shared tests. When the real engine arrives at C11 it
gets the same three lines and the same tests.

The rules encoded:

- satisfies the Protocol, reports a non-empty catalog, has genres for onboarding
- all three flows return well-formed responses
- **`intent()` with two different texts must not return the same list** ← v1's bug, now a
  test that fails at commit time
- never recommends a game already in the user's library
- ranks are exactly 1..n, in order, no duplicates
- an unavailable lane gives a reason and returns no items
- explanations come from evidence that passes the contract
- the counterfactual swap works (needed for claim C6)
- `browse()` paginates, `search_titles()` matches, accept-rate counts don't exceed totals

**The pattern worth internalising:** when a post-mortem identifies a failure that was
*silent*, the fix is a test in the shared suite, not a note in the docs. A note gets read
once. A test gets checked forever.

**The honest limit:** this proves *consistency*, not *correctness*. It cannot tell you the
SID-LLM's NDCG is any good. It only tells you every backend behaves the same way at the
interface.

---

## `stub.py` — a fake recommender

The largest single file, and the reason the UI can be built today.

It implements every Protocol method over a **synthetic catalog** of 264 invented games
(12 genres × 2 subgenres × 11 games) with names like *Crimson Vale* and *Hollow Circuit*.

**What makes it useful rather than a throwaway mock:**

*Its semantic IDs are genuinely hierarchical.* Every game in a subgenre shares a
`(level 0, level 1)` prefix, exactly like real RQ-VAE output. So prefix matching, the
evidence chips, and the shared-ancestry explanation all run against real structure. A mock
returning `sid = "fake"` would let the UI render and prove nothing.

*The three lanes score by genuinely different mechanisms:*

| lane | how it scores |
|---|---|
| SID_LLM | shared prefix depth with the library, squared |
| SASREC | dot product against a stand-in dense vector |
| POPULARITY | interaction count only |

So they disagree, and the side-by-side comparison — the whole point of the product screen —
actually shows something. There's a test asserting the three never return identical lists.

*Everything is deterministic.* IDs come from hashing strings, never from a random seed, so
two runs produce byte-identical catalogs. Screenshots and tests don't drift.

*`intent()` really reads the text*, because it has to pass the same conformance test as the
real engine.

**The safeguard.** `health()` returns a warning:

> SYNTHETIC BACKEND — this catalog is generated, not learned. Nothing on screen is evidence
> for any claim in the problem statement.

The UI is required to render it, and there's a test asserting the warning exists. A
synthetic backend must never be demoable as real — with the stub now in place until C11,
that safeguard matters more, not less.

---

## The scaffold files

**`pyproject.toml`** — one file configuring the package plus three tools.

*ruff* formats and lints (fast, replaces black + flake8 + isort). *mypy* type-checks —
**strict on `contracts/` only**, because an error in the seam propagates everywhere while
strict typing over training code is friction with little payoff. *pytest* with three marks:

| mark | needs | runs in CI |
|---|---|---|
| `smoke` | nothing | yes — ~1 second |
| `artifacts` | a built artifact tree | no |
| `slow` | GPU / training | no |

**Tests live inside each component** (`src/recsys/contracts/tests/`) rather than a
top-level mirror tree. A component and its tests move together, get deleted together, and
"is this component done?" is answerable by looking at one directory. The cost is that it's
non-standard and needs `pythonpath` configured.

**`.pre-commit-config.yaml`** — runs format, lint, type-check and smoke tests before each
commit, plus a hard block on any file over 2 MB. That last one matters: `embeddings.npy` is
69 MB and the v1 chat adapter is 17 GB. One careless `git add -A` without it is a
catastrophe.

**`.github/workflows/ci.yml`** — the same gate on every push. CPU-only, no data, because
the stub needs neither.

**`Makefile`** — `make check` runs the whole gate. (`make` isn't installed on this machine
yet; `CLAUDE.md` has the raw command line.)

---

## The current state

```
46 tests passing · ruff clean · mypy clean · ~1 second
```

Zero of those tests touch a model, a corpus, or a GPU — and that's the point.

---

**Next:** [The evidence contract](03-the-evidence-contract.md) — the part that carries the
project's actual claim.
