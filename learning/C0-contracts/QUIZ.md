# C0 · Interview Q&A — contracts, architecture, evaluation hygiene

*Questions an interviewer would actually ask about this component. Model answers are
written the way you'd want to say them out loud: claim first, then the reason, then the
tradeoff you accepted.*

---

### Q1 · You built a Protocol layer before you had a single model. Isn't that premature abstraction?

**A.** It would be, if the abstraction were speculative. This one was derived from a
concrete failure in v1: the UI imported `build_engine()`, which imported checkpoints, so
the UI couldn't be touched without the full artifact tree present, and every stage that
landed rippled upward into the page code.

The Protocol has ten methods and they map one-to-one onto things the spec already says the
product does — three flows, refinement, explanation, day-zero ingestion, health, feedback.
I'm not guessing at future needs; I'm naming requirements that are already written down.

What it buys concretely: the UI gets built before stage 01 runs; CI runs on a GPU-less
runner because smoke tests only touch the stub; and the ablation grid in the spec — semantic
vs random IDs, trie on/off, fusion on/off — becomes "instantiate a different service"
rather than "fork the app". That last one is the real payoff, because that grid is the
research contribution.

The tradeoff I accepted: ten methods is a wide interface, and every new backend pays the
cost of implementing all of them. I judged that acceptable because there will only ever be
three backends.

---

### Q2 · Why a `typing.Protocol` rather than an abstract base class?

**A.** Structural versus nominal typing. With a Protocol, `StubService` satisfies
`RecommenderService` without importing it — which matters because some implementers
(training-adjacent code) have no other reason to know the serving layer exists. An ABC
would force an import edge purely to satisfy the type system.

The cost is that the interpreter doesn't enforce conformance at class-definition time. A
missing method is a runtime `AttributeError` instead of a `TypeError` at import. I
compensate two ways: mypy checks it statically, and `conformance.py` is a shared pytest
class every backend inherits, so a missing or misbehaving method fails at commit time.

The line I'd land on: **a Protocol without a shared conformance suite is just a comment.**
The suite is what makes the abstraction real.

---

### Q3 · Walk me through what makes an explanation "faithful" in your system, and how you'd measure it.

**A.** Faithfulness is defined against an explicit evidence payload, not against the world
and not against the model's internals. The payload has exactly five fields — user library,
candidate facts, the semantic-ID relationship, the lane signal, and optional RAG snippets —
and `claim_surface()` flattens it into a dict of atomic facts.

That flattening is the trick. It turns "is this explanation faithful?" from a judgement
call into **set membership**: decompose the explanation into atomic claims, and any claim
not entailed by a value in the surface is a hallucination by definition. The judge isn't
deciding what counts as grounded; the contract already did.

Measurement is two-pronged. Faithfulness rate = supported claims / total claims, via
LLM-as-judge with claim decomposition, cross-checked on a human sample of 100. But the
sharper test is **counterfactual sensitivity**: swap the evidence for a different candidate
and regenerate. If the explanation barely changes, it was never grounded — it was a
template with a title slotted in. `EvidencePayload.with_candidate()` makes that one call.

One caveat I'd state unprompted: this measures faithfulness to the *payload*, not to the
model's actual computation. These are post-hoc rationalisations over auditable inputs.
Useful and testable, but not mechanistic interpretability, and I'd say so in the writeup.

---

### Q4 · Your spec says an explanation must always name which library item drove the recommendation. You didn't implement that. Why not?

**A.** Because enforcing it literally *generates the thing it forbids*.

The rule exists to ban "because you like action games" — a template with no specific
grounding. But the popularity floor is popular for everyone; it genuinely has no personal
driver. If I require it to name one, the explainer has to invent a connection, and I've
produced exactly the template I was trying to outlaw. Cold-start users have the same
problem from the other direction: no library at all.

So I split capability from obligation. `is_personalized` is True iff some library item
actually shares a semantic-ID prefix with the candidate. The explainer may name a driver
**only when that's True, and must when it is.** `violations()` then catches internal
inconsistency: a claimed prefix depth with nobody named, a name with depth zero, or a cited
game that isn't in the library.

The unpersonalised branch is honest rather than silent — it says "no item in your library
shares its semantic-ID prefix, so this is not a personalised pick." Which is arguably a
better product behaviour than a fabricated reason.

The general point: a rule written for the common case usually has a boundary the prose
didn't consider, and the boundary is where the real design decision is.

---

### Q5 · What breaks if two items get the same semantic ID?

**A.** Several things, in increasing order of subtlety.

Mechanically: the SID→item map stops being a function. Trie-constrained beam search
decodes a leaf and can't resolve which item it meant, so top-K is ill-defined. That's why
the design is 3 RQ-VAE levels plus a **4th collision-breaking code** — TIGER's shape, and
what `sid=(l0, l1, l2, uniquifier)` encodes here.

Evaluation-wise it's worse, because it's silent. Recall@10 quietly becomes ambiguous: if
the target collides with another item, do you count the hit? Either answer biases the
number, and neither is visible in the output.

For explanations it corrupts the evidence: `cluster_size` and `matched_library_titles` are
computed from prefix overlap, so a collapsed codebook inflates every cluster and makes
every explanation cite the same handful of games. The explanation still *reads* fine —
that's what makes it dangerous.

The upstream cause is usually codebook collapse, so the defence is at stage 03: k-means
init, dead-code revival, and logging perplexity / active-code count / Gini **per level**.
The failure signature from the literature is Level-0 perplexity ≈ active codes ≪ codebook
size with Gini > 0.85. And there's a hard invariant to assert: the uniquifier must never
exhaust, which is a real risk when day-zero items land on already-crowded prefixes.

---

### Q6 · Your `candidates_considered` field means the catalog size for one lane and the beam width for another. Isn't that inconsistent?

**A.** It's the point, not an inconsistency. That asymmetry *is* claim C2.

The item-ID baseline is O(N): to produce a top-10 it computes a dot product against every
item embedding. The generative lane is O(beam × 4 decode steps) — it never enumerates
candidates, it emits four tokens. So for SASRec the field is the catalog size and for
SID-LLM it's the beam width, and the gap between those two numbers is exactly what the
latency-vs-catalog-size curve is measuring.

Normalising them would erase the claim. What I do instead is label it in the UI: the
response carries a `source` string, and the SID-LLM lane says "generative retrieval
enumerates nothing."

The honest caveat: constant-time in catalog size isn't the same as *fast*. Beam search has
real overhead versus a single MIPS query, and at a 12k–26k catalog the baseline's matmul is
already cheap. The claim only pays off as N grows, which is why the protocol measures at
three catalog sizes including a synthetic 100k.

---

### Q7 · Why did you build the evaluation harness before the models, and why no sampled negatives?

**A.** Because building eval after the models means grading your own homework. Every
knob — which RQ-VAE config to pick, whether LIGER fusion helps — is a decision you can only
make against a metric you trust, and a metric written *after* you've seen preliminary
results is a metric shaped by them.

On sampling: Krichene & Rendle showed sampled metrics are inconsistent with their exact
versions — they don't preserve relative statements, *not even in expectation*. So "A beats
B on sampled Hit@10" tells you nothing reliable about A vs B on the real metric. At very
small sample sizes every metric collapses toward AUC.

v1 reported Hit@10 over 100 sampled negatives on 2,000 users. At a 12k–26k item catalog,
full-catalog ranking is a matmul that takes seconds. There is no cost argument for
sampling, so there's no excuse.

The related discipline from Ferrari Dacrema et al. — 11 of 12 reproducible neural methods
lost to well-tuned simple baselines — is why the popularity floor is a first-class lane in
the type system rather than a footnote. If the SID-LLM can't beat a *tuned* popularity
baseline and a *capacity-matched* SASRec, that's the finding, and the design makes it
impossible to quietly omit.

---

### Q8 · You put tests inside each component package instead of a top-level `tests/` tree. Defend that.

**A.** A component and its smoke test move together, get deleted together, and get
reviewed together. When the RQ-VAE package gets swapped for residual k-means, its tests go
with it — there's no orphaned file in a mirror tree that silently stops testing anything.

It also makes the "definition of done" per component checkable by looking at one
directory: does `src/recsys/<c>/tests/` exist and does it pass?

The costs are real: it's non-standard, so `pythonpath` and `testpaths` need configuring,
and tests ship inside the installed package unless excluded at build time. For a research
repo that's never pip-installed by a third party, I traded packaging cleanliness for
locality.

The cross-cutting piece stays shared: `conformance.py` lives *in* `contracts/` because it
belongs to the interface, not to any one implementation, and each backend's own test file
just inherits from it.

---

## Follow-ups an interviewer would push on

**F1 · "Your stub passes the conformance suite. Doesn't that just prove the stub matches
the tests you wrote for it?"**

Partly, yes — and that's the honest limit. The suite proves *consistency*, not
*correctness*. It can't tell you the SID-LLM's NDCG is any good; it only tells you every
backend behaves the same way at the interface.

The real test is when the trained engine has to pass the same suite unmodified and slot in
under a UI that was never written against it. Until then I have one implementation and a
suite, which is weaker evidence than it looks.

I'd also volunteer the sequencing risk: the project scope puts that test late, because
everything is built from scratch and there's no intermediate backend to validate against
earlier. If the Protocol needs changing then, the cost is paid with the whole app on top of
it — which is the situation the seam existed to prevent. I'd take that trade knowingly
rather than claim it's free.

The guard against tests-that-only-fit-the-stub is that the invariants are all
implementation-independent statements: no duplicates, no owned items, ranks are 1..n,
unavailable lanes explain themselves, intent output varies with intent input. None of those
reference anything the stub does specially.

**F2 · "You're claiming semantic IDs enable day-zero cold start. But LIGER reports TIGER
scoring 0.0 cold-start Recall@10 on Beauty, Toys and Steam. How is your claim not already
falsified?"**

It might be, and the protocol is written so that result would be reportable rather than
buried — C3's kill condition is "SID-LLM recall on day-zero items ≈ random floor."

But the LIGER finding is more specific than "semantic IDs don't help cold start." Their own
diagnosis is that the bottleneck is the *decoding*, not the representation: an unseen
item's generation probability never clears the threshold to enter the beam. The
representation assigns it a sensible ID; beam search just never visits it. Evidence for
that reading is that their fix is a decoding-side change — fuse a dense cosine objective,
augment the candidate set with cold items, re-rank — and it lifts Beauty cold-start
Recall@10 from 0.0 to about 0.10 without changing how the SIDs are built.

So the design budgets for it rather than assuming it away: the LIGER-style dense fusion
re-rank is component C10, not an optional extra. And there's a second-order effect worth
knowing — cold-start recall *falls* as K grows (0.10 at K=20 down to 0.037 at K=all)
because re-ranking dilutes the cold items, so beam width is a genuine accuracy tradeoff in
both directions, not just a cost knob.

The claim I'd actually defend in a writeup is narrower than the marketing version: semantic
IDs make a day-zero item *addressable* without retraining, which an item-ID model cannot do
at all. Whether the decoder *reaches* it is a separate, measurable question, and it may
well need fusion to answer yes.
