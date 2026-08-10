# C0 explained · 3 — The evidence contract

*The project's title is "A Generative Game Recommender **That Explains Itself**". This file
is where that second half stops being a slogan.*

---

## The problem with explanations

Ask a language model to explain a recommendation and you get something fluent:

> *Blasphemous is a fantastic choice! Its dark atmosphere and challenging combat make it
> perfect for fans of the genre, and its stunning pixel art will keep you engaged for
> hours.*

It reads well. Now ask three questions:

- Did the model *actually* recommend it for those reasons? (No — it emitted four tokens.)
- Is any of it verifiably true? ("Stunning" isn't checkable. "Hours" is invented.)
- Would it be different for a different game? (Swap in almost any indie action game and
  the paragraph still fits.)

That last one is the killer. **If an explanation fits any candidate, it explains nothing.**
It's a template with a title dropped in.

And it's dangerous precisely because it's *fluent*. A bad recommendation is visible. A bad
explanation reads exactly like a good one.

---

## The fix: decide up front what the explainer is allowed to know

Instead of handing the model everything and hoping, we define — in code — the **complete
set of facts** it may use. Nothing else is admissible.

From [evidence.py](../../../src/recsys/contracts/evidence.py):

```python
EvidencePayload
 ├── candidate         title, genre, platform, description snippet
 ├── user_library      [(title, genre, platform), ...]
 ├── sid_relationship  shared prefix depth, WHICH library items match,
 │                     what that cluster contains, how big it is
 ├── lane_signal       which model surfaced it, at what rank, what score
 └── rag_evidence      [(source, quoted snippet)]  — optional, live web data
```

If a claim in an explanation doesn't trace to one of these fields, it's a failure — and a
*specific, locatable* one, not a matter of taste.

The `sid_relationship` field is the one that only exists because of this project's design.
It's the shared-prefix idea from
[foundations/02](../../foundations/02-semantic-ids.md): the model has a **structural**
reason to offer — shared ancestry in a learned hierarchy — that an item-ID model simply does
not possess. That's the connection between the representation research and the product
claim, and it's why the explanation layer belongs to *this* project rather than being
bolted onto any recommender.

---

## Rule 1 → `claim_surface()`

The spec says: *any claim not supported by a payload field is a failure, not a stylistic
issue.*

Fine as prose. Useless as a test — until you flatten the payload into the actual set of
admissible facts:

```python
payload.claim_surface()
# {
#   'candidate_title':             'Blasphemous',
#   'candidate_genre':             'Metroidvania',
#   'candidate_platform':          'PC',
#   'candidate_description':       'A punishing 2D action-platformer...',
#   'sid_shared_prefix':           '12·45',
#   'sid_shared_depth':            '2',
#   'sid_matched_library_items':   'Hollow Knight, Ori and the Blind Forest',
#   'sid_cluster_contains':        'hand-drawn 2D exploration platformers',
#   'sid_cluster_size':            '37',
#   'lane':                        'SID-LLM (primary)',
#   'lane_rank':                   '1',
#   'lane_score':                  '0.8300',
#   'user_library':                'Hollow Knight (Metroidvania, PC); Ori (...)',
# }
```

Now "is this explanation faithful?" becomes **set membership**. Break the explanation into
atomic claims, check each against this dict, count the fraction supported. The judge isn't
deciding what counts as grounded — the contract already did.

That's the difference between a metric and an opinion.

One deliberate detail: **empty fields are omitted, never included as `""`.** A judge given
`sid_shared_prefix: ""` might treat the empty string as support for something. Absent means
absent. There's a test for it.

---

## Rule 2 → `is_personalized`, and the interesting mistake

The spec says: *the explanation must name **which** library item drove the recommendation.
"Because you like action games" is a template; "shares a semantic family with Hollow Knight
and Ori, both in your library" is grounded.*

Clear enough. I implemented it literally: *if the user has a library and no library item is
linked to the candidate, that's a contract violation.*

**And it was wrong.**

Consider the popularity floor. It recommends the most-played games in the catalog. It is
popular **for everyone**. It has no personal driver — that's what makes it a *floor*.

Demand that it name a library item, and the explainer has to **invent a connection**. Which
produces... exactly the "because you like action games" template that Rule 2 exists to ban.

**The rule, enforced literally, generates the thing it forbids.**

Cold-start users hit the same wall from the other side: no library at all, so nothing to
name, so every explanation is a violation before it's written.

### The fix: separate *can* from *must*

```python
@property
def is_personalized(self) -> bool:
    return bool(self.sid_relationship.matched_library_titles)
```

The rule becomes: **the explainer may name a library item only when this is True, and must
when it is.**

- Personalised → *"shares the first 2 semantic-ID codes (12·45) with Hollow Knight and Ori
  in your library — a cluster of 37 hand-drawn 2D exploration platformers."*
- Not personalised → *"surfaced by Popularity (floor) at rank 1. No item in your library
  shares its semantic-ID prefix, so this is not a personalised pick."*

The second is honest rather than silent, and arguably better product behaviour than a
fabricated reason.

### `violations()` still catches the real breaches

Three things remain hard errors:

| breach | why it's fatal |
|---|---|
| claims prefix depth 2 but names nobody | the unnameable template — Rule 2's actual target |
| names a driver but reports depth 0 | asserts a link with no structural basis |
| cites a game not in the user's library | hallucinated a title the user never played |

Plus: a candidate with no title.

### The transferable lesson

A rule written for the common case usually has a boundary the prose didn't consider, and
**the boundary is where the real design decision lives**. Implementing a spec literally
without checking its edges is how you end up with software that satisfies its requirements
and fails its purpose.

Worth having in your pocket for an interview. It's a better answer than "I followed the
spec."

---

## Rule 3 → `chips()`

*The evidence chips render under the card. A user can audit the reason.*

```python
payload.chips()
# [('genre',    'Metroidvania'),
#  ('platform', 'PC'),
#  ('sid',      '12·45·200·1'),
#  ('prefix',   'L2 match · 12·45'),
#  ('library',  'Hollow Knight'),
#  ('library',  'Ori and the Blind Forest')]
```

The audit trail is a **UI primitive**, not an afterthought — the payload knows how to render
itself, so the chips can't drift out of sync with the facts the explanation was built from.

---

## Claim C6 → `with_candidate()`

Here's the sharpest test in the whole project, and the one most systems fail.

Take an explanation. Now **swap the evidence for a different game, keep the same user, and
regenerate.**

If the new explanation is nearly identical to the old one, it was never grounded. It was a
template with a title slotted in. This is **counterfactual sensitivity**, and it's the kill
condition for claim C6: *if counterfactual sensitivity is low, the claim dies.*

The contract makes it one call:

```python
swapped = original.with_candidate(other_candidate, other_relationship)
```

One deliberate subtlety: **`with_candidate()` drops `rag_evidence`.** Those live web
snippets were fetched for the *original* game — reviews about Blasphemous. Carrying them
into a counterfactual about Stardew Valley would let the new explanation cite evidence that
doesn't belong to it, and inflate the sensitivity score with borrowed support. There's a
test asserting they're dropped.

---

## Why `Explanation` carries its own evidence

```python
@dataclass(frozen=True)
class Explanation:
    text: str
    evidence: EvidencePayload  # ← travels with it, always
    supported_claims: int | None
    total_claims: int | None
```

An explanation detached from its evidence **cannot be audited**, and auditing it is the
entire point. If you find a suspicious explanation in a log three weeks later, you need the
exact payload it came from — not a reconstruction, which might differ.

Which is also why every contract dataclass is `frozen=True` (immutable). An audited
explanation must show the payload it was *actually* generated from, not one that was
modified afterwards. There's a test that mutating one raises.

`faithfulness` returns `None` until a judge has scored it — deliberately, so an unevaluated
explanation can never be mistaken for a perfect one.

---

## The limit, stated plainly

This measures faithfulness **to the evidence payload**, not to the model's actual
computation.

These are *post-hoc rationalisations over auditable inputs*. The SID-LLM emitted four
tokens; it did not reason in English about Hollow Knight. The explanation is constructed
afterwards from facts we can verify — which is genuinely useful and genuinely testable, but
it is **not** a window into what the model did internally.

The problem statement lists this under "what this project does not claim", and says to state
it out loud in the writeup. Saying it unprompted is the difference between a portfolio
project and a demo.

---

## What's built vs what's next

**Built (C0):** the payload structure, all three rules as executable methods, the
counterfactual probe, and 20 tests covering the rules themselves.

**Not built:** the actual explainer. The stub uses a template — deliberately, and it's
labelled as such in the code. The real one is an LLM constrained to the payload, arriving
at **C12**, together with the faithfulness judge (claim decomposition + support checking)
and the counterfactual sensitivity measurement.

The order is intentional: **the contract before the generator.** Build the explainer first
and you'd be tuning prompts against a standard that doesn't exist yet, with no way to tell
whether a change made things better.

---

**Back to:** [C0 index](../) · [foundations](../../foundations/) ·
[the dense NOTES.md](../NOTES.md)
