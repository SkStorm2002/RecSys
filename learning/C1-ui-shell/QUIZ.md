# C1 · Interview Q&A — UI architecture, testing, honest interfaces

---

### Q1 · How do you unit-test a Streamlit app? Most people say you can't.

**A.** You mostly don't test Streamlit — you arrange for there to be very little Streamlit
to test.

Every component splits in two. A pure `card_html(item) -> str` holding all the logic —
escaping, truncation, chip ordering, overflow counting — and a render wrapper that is
literally `st.markdown(card_html(item), unsafe_allow_html=True)`. The builders are ordinary
functions, so they get ordinary tests. Of 62 UI tests, 55 need no browser, no app context,
and no Streamlit runtime.

The rule I hold myself to: if a render wrapper grows a branch, that branch belongs in the
builder where it can be tested.

Same trick for state. `AppState` wraps a `MutableMapping` rather than reaching for
`st.session_state` directly, so tests construct one over a plain dict and exercise every
transition — including a parametrised test that every mutator invalidates the cached
response.

Then one layer of genuinely end-to-end coverage: Streamlit's own `AppTest` harness runs the
script in-process with a simulated session. Seven tests, about ten seconds, and they stay
in the smoke suite because a UI that doesn't boot isn't a lint error, it's a broken app.

What this doesn't cover, and I'd say so unprompted: visual regression. I test that a card
*contains* its lane accent, not that it *looks* right. Catching that needs screenshot
diffing, which I'd add only if the design started churning.

---

### Q2 · You're using `unsafe_allow_html` throughout. Isn't that an XSS risk?

**A.** It's a risk you take on deliberately and then close, rather than one you avoid by
accepting a worse UI.

The threat model here is narrower than a public web app — this is a research demo, not
multi-tenant — but the data is genuinely untrusted. Catalog titles come from scraped Amazon
and Steam metadata. Real titles contain `&` (*Ratchet & Clank*); scraped descriptions
contain tags. Unescaped, the mild case is a broken layout and the bad case is injection.

So the closure is structural: `html.esc()` is the only path to markup, every `*_html()`
builder goes through it, and there are four tests — one feeds a title carrying
`<img src=x onerror="alert(1)">` and asserts it comes out inert.

One subtlety worth mentioning because it's the bug people actually ship: **truncate before
escaping.** `&` is one character to a reader and five to `len()`. Truncate after escaping
and you cut mid-entity, producing `&am`. There's a test pinning the order.

The alternative — sticking to native Streamlit widgets — would mean no lane-coloured
borders, no evidence chips, no card hierarchy. For a project whose whole point is making
evidence auditable at a glance, that's not a trade I'd take.

---

### Q3 · What's the single most likely bug in a UI like this, and what did you do about it?

**A.** Stale cached results. Not a crash — a UI showing a recommendation list computed from
a library the user has since changed. Nothing errors. The numbers are just quietly wrong,
and it looks exactly like a working app.

It's likely because Streamlit reruns the whole script on every interaction, so caching the
response is the natural optimisation, and *remembering to clear it* is a manual step at
every mutation site. Miss one and you've shipped it.

The fix is to make it not a manual step. `AppState._invalidate()` is called by every
mutator — add, remove, clear, genres, platforms, top-k — and a parametrised test walks all
six and asserts each one clears the cache. Adding a seventh mutator without invalidation
fails a test I don't have to remember to write.

The inverse is tested too: recording a 👎 must **not** invalidate, or every reaction would
trigger a full re-rank. Both directions matter, and getting one right while breaking the
other is easy.

---

### Q4 · You built a full UI before training a single model. How is that not wasted work?

**A.** Because it isn't built against a model — it's built against the `RecommenderService`
Protocol, and the Protocol was derived from the spec, not from any implementation.

The whole UI imports the Protocol. Exactly one file, `backend.py`, names a concrete class,
and it's selected by an environment variable. When the trained engine arrives, that's a
one-line change and the UI doesn't learn the difference.

What makes the work *real* rather than mocked is that the stub isn't a mock. Its semantic
IDs are genuinely hierarchical — items in a subgenre share an (L0, L1) prefix, like real
RQ-VAE output — so prefix matching, evidence chips and shared-ancestry explanations all run
against real structure. Its three lanes score by three genuinely different mechanisms, so
the side-by-side comparison shows real disagreement and the disagreement code gets
exercised.

The honest counter, which I'd raise myself: this is the *design* validated, not the
*integration*. Because this project builds everything from scratch, there's no intermediate
backend between the stub and the real engine, so the first proof the Protocol is correct
arrives late — with the whole app already on top of it. That's a real risk, and it's
recorded in the changelog rather than smoothed over. What limits it is that every
conformance invariant is implementation-independent, so passing them says something about
the interface rather than about fake data.

---

### Q5 · Three lanes side by side looks impressive. How do you know it isn't decorative?

**A.** You measure it, which is exactly the thing a three-column layout doesn't do.

If all three lanes return the same ten games, the screen looks like a rigorous comparison
and contains no information. So `lanes.py` computes disagreement: `exclusive_items()` gives
what only one lane surfaced, and `pairwise_overlap()` gives Jaccard between each pair.

The header shows "N only here" — a lane with zero exclusives is contributing nothing the
others don't already say. And two lanes at Jaccard 1.0 trigger a red banner, because that
usually means one isn't conditioning on what it should be. Which is a real failure mode
here: v1's chat lane silently ignored the user's message, and that's what it would look
like.

They're pure functions on `RecResponse`, so the research console reuses them unchanged. The
demo and the writeup then report the same numbers from the same code, which is the point —
a screen that agrees with the paper because it computes the paper's numbers, not because
someone kept them in sync.

---

### Q6 · Your UI is running on fake data. How do you stop someone screenshotting it as a result?

**A.** Two ends, both tested, because a disclosure that exists and isn't shown is no
disclosure.

The stub's `health()` returns a warning: *"SYNTHETIC BACKEND — this catalog is generated,
not learned. Nothing on screen is evidence for any claim in the problem statement."* A test
in the serving suite asserts the warning exists. A separate `AppTest` in the UI suite
asserts it's actually rendered on the page. Delete either end and CI fails.

It renders as a warning banner at the top of every page, not tucked in a status panel.

This matters more than it looks. The stub is the only backend until C11, which is a long
stretch during which a screenshot could circulate as a finding. And the failure mode is
soft — nobody lies, someone just crops the banner. Making it structural, and load-bearing
in two test suites, is the version that survives.

---

### Q7 · Why does the card carry the lane colour instead of the column it's in?

**A.** Because cards get moved and columns don't follow them.

A card appears in its lane's column, but also in the evidence drawer, in a chat reply, and
later in a saved list. In every one of those the column is gone — and lane identity is
precisely the thing you most need there. *Which model recommended this?* is the first
question in a comparison-driven product.

So the accent travels as a per-instance CSS variable set on the card itself, and the rank
badge and left border read from it. The card is self-describing wherever it lands.

The cost is a `style` attribute per card rather than one rule per column, which is a bit
more markup. Worth it, and it also means adding a fifth lane later is a token and a map
entry — not a hunt for every place a colour was hardcoded.

---

### Q8 · Walk me through what happens when a user clicks 👍.

**A.** Six steps, and the ordering has one non-obvious constraint.

1. Streamlit fires the button callback with the lane, the item and `Verdict.ACCEPT`.
2. `feedback_event()` builds a `FeedbackEvent`. It records **`item_id`, never `idx`** —
   row indices change whenever the catalog is re-filtered, and a log that stops meaning
   anything after a rebuild is worse than no log.
3. It goes to session state, for the live per-lane accept-rate strip in the sidebar.
4. It goes to `service.log_feedback()`, which owns the durable log.
5. On accept only, the item is added to the library — which calls `_invalidate()`, so the
   next render recomputes rather than showing a list that predates the change.
6. `st.rerun()`.

The constraint is that step 5 has to happen before the rerun, and it has to go through the
state mutator rather than appending to the list directly — otherwise invalidation is
skipped and you get exactly the stale-cache bug from Q3. Which is why `state.library`
returns a *copy*: appending to it does nothing, so the mistake fails loudly instead of
silently.

---

## Follow-ups an interviewer would push on

**F1 · "You have 62 UI tests and none of them check that anything looks right. What are
they actually worth?"**

Fair, and I'd concede the framing before pushing back on the conclusion.

They're worth what unit tests are always worth: they catch the class of bug that is silent.
An unescaped ampersand, a chip row that reorders between renders, a lane header claiming
"4 ms" for a lane that never ran, a `+3` overflow that silently drops chips instead of
counting them. None of those throw. All of them survive a casual look at the page.

What they're *not* worth is anything about layout, contrast, or whether the thing is
pleasant. For that the honest answers are looking at it, and screenshot diffing if the
design starts churning enough to justify the maintenance.

I'd also flag the sharper limit: my tests assert a card *contains* `--rs-lane-primary`.
They cannot tell whether that variable resolves to something visible against the
background. A token typo passes every test and ships an invisible card. That's a genuine
blind spot, and the mitigation is that theme tokens are one small file that gets read
rather than trusted.

**F2 · "Your preview page seeds the library automatically. Isn't that hiding the empty
state — which is the state a real new user is actually in?"**

Yes, and that's a real criticism of the preview page rather than of the design.

The reasoning was narrow: with an empty library, two of three lanes come back
`unavailable_reason="no history to condition on"`, so a page whose job is demonstrating the
design system would demonstrate two empty columns. The seeding is one line and it's
commented as a preview-only affordance.

But the empty state is not an edge case here — it's claim C4, the entire cold-start story,
and the first thing every real user sees. Papering over it in the one place the UI is
currently visible is how it stays untested until late.

Two things I'd point at. The empty state *is* exercised — the cold-start tab runs with no
history, and the lane component has a dedicated `rs-lane-empty` rendering with a test
asserting an unavailable lane reports a reason and returns no items. And C2's onboarding
flow starts at `Stage.GENRES` with an empty library by construction, so the real product
path can't skip it.

Still, the right fix is a toggle on the preview page rather than an unconditional seed, so
both states are one click apart. That's a small change and I'd take it.
