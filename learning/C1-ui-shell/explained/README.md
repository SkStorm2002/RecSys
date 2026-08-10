# C1 · explained

*The unhurried version of [`../NOTES.md`](../NOTES.md).*

---

## What C1 is

A working Streamlit app — design system, components, session state, navigation — with
**no model behind it**. It runs on the synthetic stub from C0 and will run on the trained
engine at C11 without a single UI edit.

Start it:

```bash
streamlit run ui/app.py          # or: make ui-stub
```

---

## The one idea to take away

**Split every component into a pure function and a thin wrapper.**

```python
def card_html(item) -> str:  #  ← all the logic. A normal function. Testable.
    ...


def render(item) -> None:  #  ← one line. Nothing to get wrong.
    st.markdown(card_html(item), unsafe_allow_html=True)
```

"Streamlit apps can't be tested" is true of apps where the logic is tangled into the
rendering calls. Move the logic out and it stops being true: 55 of this UI's 62 tests need
no browser, no app context, and no Streamlit runtime.

The discipline that keeps it honest: **if a render wrapper grows an `if`, that `if` belongs
in the builder.**

---

## The four files that carry the design

| file | what it decides |
|---|---|
| [theme.py](../../../ui/theme.py) | every colour, radius and size, as CSS variables. Lane colour is defined once here and read everywhere |
| [state.py](../../../ui/state.py) | session state as named properties instead of a string-keyed dict, so a typo is an error rather than a new empty key |
| [backend.py](../../../ui/backend.py) | **the only file in the UI that names a concrete recommender.** One line changes at C11 |
| [components/](../../../ui/components/) | html · chips · cards · lanes · panels — each a pure builder plus a wrapper |

---

## Three decisions, and why

### Lane colour means something

SID-LLM is always violet. SASRec is always cyan. The floor is always amber. Same accent on
the card border, the rank badge, the lane header, and later the research table.

Not a style choice — a **reading aid**. In a screen whose whole purpose is comparing three
models, "which model said this?" is the first question, and colour answers it without a
label. A test asserts no two lanes share an accent or a glyph.

### The card carries its own colour, the column doesn't

A card shows up in its lane's column — but also in an evidence drawer, a chat reply, and
later a saved list. In all of those the column is gone, and that's exactly where you most
need to know which model produced it. So the accent rides on the card itself as a
per-instance CSS variable.

### An unpersonalised "why" *looks* unpersonalised

When the evidence has no library driver — the popularity floor, or a brand-new user — the
explanation renders in muted italics, visually distinct from a grounded one:

> *Crimson Vale is surfaced by Popularity (floor) at rank 1. No item in your library shares
> its semantic-ID prefix, so this is not a personalised pick.*

This is the UI half of the honesty the [evidence
contract](../../C0-contracts/explained/03-the-evidence-contract.md) enforces in the data.
A generic reason dressed up to look personal is exactly the failure both halves exist to
prevent.

---

## The bug this UI would actually have shipped

Not a crash. **A stale list.**

Streamlit reruns the whole script on every click, so caching the recommendation response is
the obvious optimisation — and then *remembering to clear it* becomes a manual step at
every place the library changes. Miss one, and the app shows recommendations computed from
a library the user has since edited.

Nothing errors. The numbers are just wrong, and it looks like a working app.

So it isn't a manual step. Every mutator calls `_invalidate()`, and a parametrised test
walks all six — add, remove, clear, genres, platforms, top-k — asserting each one clears
the cache. A seventh mutator added without invalidation fails a test nobody had to remember
to write.

The inverse is tested too: a 👎 must **not** invalidate, or every reaction would trigger a
full re-rank.

And `state.library` returns a *copy*, so appending to it directly does nothing — the
mistake fails loudly instead of silently skipping invalidation.

---

## Why `unsafe_allow_html` everywhere, and what it obliges

Native Streamlit widgets can't do lane-coloured borders, evidence chips, or card hierarchy.
For a project about making evidence auditable at a glance, that's not a trade worth taking
— so the UI writes its own HTML.

The obligation that comes with it: **every string from data gets escaped.** Catalog titles
are untrusted — real Amazon titles contain `&` (*Ratchet & Clank*), scraped descriptions
contain tags. So `esc()` is the only route to markup, and four tests enforce it, one of
them feeding a title carrying `<img src=x onerror="alert(1)">`.

One subtlety worth knowing because it's the bug people actually ship: **truncate before
escaping.** `&` is one character to a reader and five to `len()`. Truncate afterwards and
you cut mid-entity, producing `&am`.

---

## What makes the comparison more than three columns

Three columns side by side look rigorous whether or not they say anything different. If
every lane returns the same ten games, the screen is decoration.

So it's measured:

- **`exclusive_items()`** — what only *this* lane found. The header shows "N only here". A
  lane with zero exclusives is contributing nothing the others don't already say.
- **`pairwise_overlap()`** — Jaccard between each pair. Two lanes at 1.0 trigger a red
  banner, because that usually means one isn't conditioning on what it should be. Which is
  a real failure mode: v1's chat lane silently ignored the user's message, and this is what
  that would look like.

Both are pure functions on a `RecResponse`, so the research console reuses them unchanged —
the demo and the writeup end up reporting the same numbers because they run the same code.

---

## What isn't here

No login, no onboarding, no product pages — those are **C2**. The single `preview` page
exists so the design system can be *seen* working, and gets deleted or demoted to a
developer route when the real pages land.

One thing it does carry that's worth noting: a **Seed / Empty** toggle for the library. An
earlier version seeded automatically so the page looked fuller, which quietly made the
empty state — the state every real user starts in, and the whole of claim C4 — the one
thing the page couldn't show. Both states are now one click apart, and two tests pin the
empty case.

---

**Current state:** 109 tests · ruff clean · mypy clean · server boots to HTTP 200.
