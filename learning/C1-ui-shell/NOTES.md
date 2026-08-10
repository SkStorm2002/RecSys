# C1 · UI shell + design system

> Dense version. [`explained/`](explained/) is the unhurried one;
> [`../foundations/`](../foundations/) covers the project-wide concepts.

*A production Streamlit UI built against the Protocol, with no model behind it.*

Files: [theme.py](../../ui/theme.py) · [state.py](../../ui/state.py) ·
[backend.py](../../ui/backend.py) · [shell.py](../../ui/shell.py) ·
[app.py](../../ui/app.py) · [components/](../../ui/components/) ·
[pages/preview.py](../../ui/pages/preview.py)

---

## 1 · What it does

```
ui/
├── app.py          entry: page config, theme, navigation table, sidebar
├── theme.py        design tokens + the one CSS injection point
├── shell.py        sidebar (library, search, top-k) and page header
├── state.py        typed wrapper over st.session_state
├── backend.py      the ONLY module naming a concrete RecommenderService
├── components/     html · chips · cards · lanes · panels
├── pages/          preview.py (C1); product pages arrive at C2
└── tests/          62 tests, incl. a real AppTest boot
```

Everything except `backend.py` imports the `RecommenderService` Protocol and never a
concrete class. That is what lets a complete UI exist before any model does.

---

## 2 · The three decisions that matter

### (a) Pure builder / render wrapper split

Every component is two functions:

```python
def card_html(item, *, lane=None, ...) -> str:   # pure — all the logic
def render(item, ...) -> None:                    # st.markdown(card_html(...))
```

All the logic — escaping, truncation, chip ordering, overflow counting, lane
disagreement — lives in the pure half. So the UI has **real unit tests** rather than a
screenshot and hope: 62 tests, of which 55 need no browser, no app context, and no
Streamlit runtime at all.

The wrapper is deliberately trivial. If a render function ever grows a branch, that branch
belongs in the builder where it can be tested.

### (b) `unsafe_allow_html` obliges you to escape everything

A design system at this level of control needs raw HTML. Catalog titles are untrusted
text: real Amazon titles contain `&` (*Ratchet & Clank*), and scraped descriptions contain
tags. One unescaped title is a broken layout; one crafted one is worse.

So `html.esc()` is the only path to markup, and four tests assert it — including a title
carrying `<img src=x onerror=...>`.

One subtlety: **truncate before escaping.** `&` is one character to a reader and five to
`len()`. Truncating after escaping cuts mid-entity and produces `&am`.

### (c) Cache invalidation is the bug this UI would actually ship

A cached recommendation list rendered next to a library that no longer matches it looks
*exactly* like a working app. Nothing errors; the numbers are just wrong.

`AppState._invalidate()` is called by every mutator — add, remove, clear, genres,
platforms, top-k — and a parametrised test asserts each one does it. Plus the inverse: a
👎 must **not** invalidate, or every reaction would trigger a full re-rank.

---

## 3 · What the design system encodes

**Lane colour is semantic, not decorative.** Each lane keeps one accent everywhere it
appears — card border, rank badge, lane header, and later the research table. A reader
learns "violet = the generative model" once. A test asserts all four lanes have distinct
accents and glyphs.

**The card carries its lane, the column doesn't.** Accent travels as a per-instance CSS
variable on the card itself, so a card stays legible when lifted into a "why" drawer or a
chat reply — where lane identity is most easily lost and most needed.

**An unpersonalised "why" looks different.** When evidence has no library driver (the
floor, or a cold-start user), the card renders `rs-why-generic` — muted italics — rather
than dressing a generic sentence as a personal one. This is the UI half of the honesty the
evidence contract enforces in the data.

**Both themes, always.** Every token is defined for light and dark, with Streamlit's own
toggle winning over the OS preference in both directions.

---

## 4 · Lane disagreement — the part a three-column layout misses

Three columns side by side look impressive whether or not they say anything different. If
all three lanes return the same ten games, the screen is decorative.

So [lanes.py](../../ui/components/lanes.py) computes it:

| function | what it answers |
|---|---|
| `item_lane_map()` | which lanes returned each item |
| `exclusive_items()` | what only *this* lane found — a lane with none adds nothing |
| `pairwise_overlap()` | Jaccard per lane pair; 1.0 means a vacuous comparison |

The header shows "N only here"; identical lanes trigger a red banner. These are pure
functions, so the research console reuses them later — what the demo shows and what the
writeup reports come from one place.

---

## 5 · Testing a Streamlit app

Three layers, deliberately:

1. **Pure builders** (55 tests) — escaping, truncation, ordering, overlap maths. Fast,
   precise, no runtime.
2. **State over a plain dict** (~25) — `AppState` holds a `MutableMapping`, so every
   transition is tested without an app context.
3. **`AppTest` boot** (7) — Streamlit's own in-process harness. The only test exercising
   `st.navigation`, `cache_resource` and real session state. ~10 s, and it stays in the
   smoke suite because *a UI that does not boot is not a lint error, it is a broken app*.

The most valuable one asserts the stub's SYNTHETIC warning is actually **rendered**. The
serving suite asserts it *exists*; this asserts the UI *shows* it. Both ends are needed —
a disclosure that is generated and never displayed is no disclosure.

---

## 6 · Gotchas

- **`app.py` needs `sys.path` setup before its imports**, because `streamlit run` puts the
  *script's* directory on the path, not the repo root. Hence the `E402` per-file ignore.
- **`ingest_live_item()` mutates the catalog**, and Streamlit reruns the page function on
  every interaction. The preview caches it in session state; without that, clicking around
  grows the catalog by one game per click.
- **`st.session_state` is a `SessionStateProxy`**, not a declared `MutableMapping` — hence
  one `cast` in `AppState.bind()`.
- **`state.library` returns a copy.** Handing out the live list lets a caller mutate state
  by accident and skip invalidation. Tested.
- **mypy excludes `tests/`**. Annotating several hundred `-> None` pytest functions buys
  nothing.

---

## 7 · What's deliberately absent

No login, no onboarding flow, no product pages — those are C2. `preview.py` exists so the
system can be *seen* working, and will be deleted or demoted to a dev route when the real
pages land.

`Stage` already exists in `state.py` (GENRES → PICKS → APP) so C2 has the enum it needs
without touching this component.
