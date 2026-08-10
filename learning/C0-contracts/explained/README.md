# C0 · explained

*The unhurried version. [`../NOTES.md`](../NOTES.md) is the dense one — read that when
these feel too slow.*

If any term here is unfamiliar, it's probably in
[foundations/05-glossary.md](../../foundations/05-glossary.md).

---

1. **[Why this component exists at all](01-the-architecture-problem.md)**
   The dependency problem told through what actually went wrong in v1, what dependency
   inversion means, and what the abstraction costs as well as what it buys.

2. **[The code, file by file](02-code-walkthrough.md)**
   Every file in C0 and the decision behind it. Enums, result types, the Protocol, the
   shared conformance suite, the stub, and the scaffold.

3. **[The evidence contract](03-the-evidence-contract.md)**
   The part carrying the project's actual claim: how "explains itself" was turned from a
   slogan into something with a pass/fail test — including the rule that was implemented
   literally, and was wrong.

---

## If you only read one thing

C0 contains **no recommendation logic**. It defines the shape of the plug every future
component must fit, so the app can be built before the models exist and doesn't have to be
rebuilt when they arrive.

Three pieces do that work:

| piece | job |
|---|---|
| **`RecommenderService`** (a Protocol) | the plug shape — thirteen things any recommender must do |
| **`conformance.py`** | one test suite every backend must pass, so the shape is enforced and not merely described |
| **`EvidencePayload`** | the only facts an explainer may use — turning "faithful explanation" into set membership |

Current state: 46 tests, ruff clean, mypy clean, about one second. None of them touch a
model, a corpus, or a GPU.
