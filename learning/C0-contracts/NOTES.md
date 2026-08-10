# C0 · Contracts + scaffold

> **This is the dense version.** If the terminology moves too fast, read
> [`explained/`](explained/) instead — same material, unhurried, no jargon assumed. And
> [`../foundations/`](../foundations/) covers the project-wide concepts (semantic IDs,
> RQ-VAE, the lanes, the metrics) that this file takes as given.

*The seam every other component plugs into. Built first because it is the only file set
that, if wrong, forces a rewrite of everything downstream.*

Files: [enums.py](../../src/recsys/contracts/enums.py) ·
[evidence.py](../../src/recsys/contracts/evidence.py) ·
[results.py](../../src/recsys/contracts/results.py) ·
[service.py](../../src/recsys/contracts/service.py) ·
[conformance.py](../../src/recsys/contracts/conformance.py) ·
[stub.py](../../src/recsys/serving/stub.py)

---

## 1 · What it does

Three things, all of them structural rather than functional:

1. **`RecommenderService` (a `Protocol`)** — the single interface between the UI and every
   backend. Ten methods covering the three user flows (cold start / sequential / intent),
   refinement, explanation, catalog browsing, day-zero ingestion, health and feedback.
2. **The evidence contract** — spec §6's payload, turned from a bullet list into a
   dataclass with three behaviours that make claim C6 *measurable*.
3. **A shared conformance suite** — one `pytest` class that the stub, the coming v1
   adapter and the eventual real engine all inherit.

Plus the scaffold: ruff, mypy (strict on contracts only), pytest with `smoke`/`artifacts`/
`slow` markers, pre-commit, CI, Makefile.

---

## 2 · Why it exists here

### The dependency inversion

Without this layer the natural shape of a research repo is:

```
ui  ──▶  engine  ──▶  sasrec.pt, rqvae.pt, sid_llm_lora/
```

The UI transitively depends on every model. That is what v1 became: `main.py` imported
`recommender.build_engine()`, which imported checkpoints, which meant the UI could not be
touched without the artifact tree present, and every stage that landed rippled upward.

C0 inverts it. Both sides now depend on an abstraction neither owns:

```
ui  ──▶  RecommenderService  ◀──  StubService (C0) / Engine (C11)
```

Concretely this buys three things the project actually needs:

- The UI is built and smoke-tested **now**, before stage 01 has run.
- The ablations in spec §11 (semantic vs random IDs, trie on/off, LIGER fusion on/off)
  become *"instantiate a different service"*, not *"fork the app"*.
- CI runs on a GitHub runner with no GPU and no 17 GB artifact tree, because the smoke
  tests only ever touch the stub.

### Why a `Protocol` and not an ABC

A `Protocol` is structural typing: `StubService` satisfies `RecommenderService` without
importing it or inheriting from it. An ABC would force every backend — including training
code that has no other reason to know the serving layer exists — to import a base class.
The tradeoff is that conformance is not enforced by the interpreter at class-definition
time, which is exactly why `conformance.py` exists to compensate.

**A Protocol without a shared conformance suite is just a comment.** That is the sentence
to remember.

---

## 3 · The three ideas worth understanding

### (a) The evidence contract is executable

Spec §6 lists a payload and three rules. The temptation is to put those rules in a prompt.
Prompts are not testable. Instead each rule became a method:

| rule | method | what it enables |
|---|---|---|
| R1 · only payload fields are admissible | `claim_surface()` | Faithfulness becomes **set membership**: flatten the payload to atomic facts, and any claim outside that set is a hallucination *by definition*. No judge subjectivity about what counts as grounded. |
| R2 · name which library item drove it | `is_personalized` + `violations()` | Catches the template failure mode before generation, not after. |
| R3 · evidence renders as chips | `chips()` | The audit trail is a UI primitive, not an afterthought. |
| C6 counterfactual | `with_candidate()` | Same user, different item, one call. The sharpest test in the spec is now one line. |

`with_candidate()` deliberately **drops `rag_evidence`**. Live snippets were fetched for
the *original* title; carrying them into the counterfactual would leak support for claims
about a different game and inflate the sensitivity score.

### (b) R2 had to be made conditional, and knowing why is the interesting part

Spec §6 rule 2 reads as absolute: the explanation *must* name which library item drove the
recommendation. The first implementation enforced exactly that — and it was wrong.

The popularity floor is popular for **everyone**. It has no personal driver. Demanding one
would force the explainer to invent a connection, producing precisely the "because you
like action games" template that R2 exists to ban. The rule, enforced literally, generates
the thing it forbids.

The fix separates *capability* from *obligation*:

```python
@property
def is_personalized(self) -> bool:
    return bool(self.sid_relationship.matched_library_titles)
```

The explainer may name a driver **only when this is True, and must when it is**.
`violations()` then catches payloads that are internally inconsistent — a claimed prefix
depth with nobody named, a name with depth 0, or a cited game the user never played.

This is a general lesson about spec-to-code: a rule written for the common case usually
has a boundary the prose did not consider, and the boundary is where the honest design
decision lives.

### (c) The conformance suite encodes v1's failure as a test

The single most valuable test in the file:

```python
def test_intent_reads_the_text(self, service):
    a = service.intent("relaxing farming and life sim", history, k=10)
    b = service.intent("brutal competitive first person shooter", history, k=10)
    assert [i.item_id for i in a...] != [i.item_id for i in b...]
```

v1's `SidLlmChat.reply()` accepted the user's message and discarded it — free-text
understanding came from bge-small, not the LLM. That is a *silent* failure: the app looked
like it worked. Any backend with that defect now fails a test at commit time.

The pattern generalises: **when a post-mortem identifies a silent failure, the fix is a
test in the shared suite, not a note in the docs.**

---

## 4 · Design decisions and their tradeoffs

| decision | why | cost |
|---|---|---|
| Tests inside each component package (`src/recsys/<c>/tests/`) | A component is never separable from its smoke test; moving it moves its tests | Non-standard; `pythonpath`/`testpaths` need configuring |
| `frozen=True, slots=True` on every contract dataclass | An explanation audited later must show the payload it was *actually* generated from, not one mutated afterwards | Updates need `dataclasses.replace` |
| `StrEnum` for lanes/flows/datasets | A typo'd lane name crashes at import, not as a silently-empty results column three hours into a run | Slight ceremony |
| mypy strict on `contracts` only | An error in the seam propagates everywhere; strict typing over training code is friction with little payoff | Type coverage is uneven by design |
| `LaneResult.unavailable_reason` instead of omitting the lane | A missing model is never mistaken for a model that returned nothing | Callers must check `.available` |
| `RecItem.item_id` alongside `idx` | Row indices change whenever the catalog is re-filtered; the feedback log must survive a rebuild | Two identifiers to keep straight |

---

## 5 · Gotchas

- **`candidates_considered` means different things per lane, on purpose.** For SASRec it
  is the catalog size (an O(N) matmul); for SID-LLM it is the beam width. That asymmetry
  *is* claim C2 — do not "normalise" it.
- **`_prefix_depth` uses `zip(..., strict=False)`.** Day-zero items and catalog items can
  in principle carry different code lengths; strict zip would raise mid-request.
- **The stub's `health()` warning is load-bearing.** The UI must render it, or a synthetic
  backend can be demoed as real. There is a test asserting the warning exists.
- **The popularity lane still excludes owned items.** It is unpersonalised in *scoring*,
  not in *filtering* — "never recommend what the user already has" is a conformance
  invariant for every lane. The first version of the test got this wrong.
- **`Explanation` carries its `EvidencePayload`.** Detaching them makes the explanation
  unauditable, which is the whole point of C6.

---

## 6 · What comes next

C1 (UI shell) consumes `RecItem.evidence.chips()` and `LaneResult` directly, and C2 builds
the pages on top.

The abstraction's real test is **C11**, when the trained `Engine` has to pass
`RecommenderServiceContract` unmodified and slot in under a UI that was never written
against it. That is a long time to run on a stub — the scope decision to build everything
in `app_v2/` from scratch removed the v1-artifact adapter that would have provided an
earlier signal. Worth knowing as a live risk rather than a settled result: if the Protocol
turns out to need changing at C11, the cost is paid with the whole app sitting on top of
it, which is exactly the situation the seam was meant to prevent.

What limits the damage is that every invariant in `conformance.py` is an
implementation-independent statement — no duplicates, no owned items, ranks are 1..n,
unavailable lanes explain themselves, intent output varies with intent input. None of them
reference anything the stub does specially, so passing them says something about the
interface rather than about the fake data behind it.
