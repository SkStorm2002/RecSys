# Data prep — quiz

*The questions an interviewer would actually ask about stage 01. Answer out loud before
reading on; the answers are the part that matters, not the recall.*

---

### 1. Walk me through what your preprocessing does.

41.2 M Steam reviews → per-user chronological sequences. Filter users to those with at least 5
reviews, take a seeded 160k subsample, drop consecutive repeats, apply a 5-core to a fixpoint,
assign dense item ids, then carve two splits and a day-zero holdout. Out: a catalog table, a
long-format interaction table, a split declaration and a stats file, each provenance-stamped
with the hashes of the four raw files consumed.

Result: 158,685 sequences, 14,624 items, 1,845,111 interactions, mean length 11.6.

---

### 2. Why does the 5-core filter need to run more than once?

Because the two thresholds interact. Dropping items with fewer than 5 users leaves some users
with fewer than 5 items; dropping those users leaves more items under threshold. A single pass
returns a frame that violates the threshold it claims to enforce — here it left 1,298 users
below 5, and took **4 rounds** to converge.

**The point to land:** this fails *silently*. You get a DataFrame and plausible counts. That is
why it is a unit test rather than a comment.

---

### 3. Why not just `drop_duplicates` on (user, item)?

Because it deletes genuine re-acquisitions. `A A A B A` should become `A B A` — the trailing `A`
is a real return to the game months later. `drop_duplicates` gives `A B`.

Only *adjacent* repeats are logging artifacts. Also needs a user-boundary guard, or a bare
`shift()` drops user 2's first row whenever it matches user 1's last.

**Bonus honesty:** on this corpus the rule removed 1 row out of 1.9 M — Steam allows one review
per user per game. It is implemented, tested, and inert here. Saying that unprompted is worth
more than the rule itself.

---

### 4. You report leave-one-out and a temporal split. Why both? Isn't one enough?

Leave-one-out is what published SASRec and TIGER numbers use, so it buys comparability. But it
leaks: it splits per user and ignores time globally, so user A's 2015 test game is predicted by a
model trained on user B's 2017 data. Real deployments never have tomorrow's data, so LOO numbers
are systematically optimistic in a way that does not transfer.

The temporal split — global cutoff at the 0.9 quantile of interactions, 2022-07-10 here — does
not leak. We report both, and treat disagreement between them as a finding: it quantifies how
much apparent skill was borrowed from the future.

---

### 5. Quantile of what, exactly?

Of **interactions**, not users. A user with 400 reviews should move the cutoff 400 times as much
as a user with one, because the split is about when the data happened, not about who produced it.
There is a test for this specifically.

---

### 6. Explain the day-zero holdout. What's the failure mode?

The claim is that a game with zero training interactions is still recommendable, because its
address comes from its description. Testing it needs items the model never trained on that still
have real interactions to score against.

**The trap:** dropping every row whose item is day-zero gives zero training interactions *and*
zero evaluation interactions. Recall is then computed over an empty set and returns a confident
**0.0** — which reads as "the method failed" when the truth is "the experiment never ran". A
disappointing number is far harder to spot than a crash.

**The fix:** assign natural roles first, then rewrite `train → holdout_excluded` only where the
item is day-zero. Rows already labelled val/test are untouched. Nothing is deleted. Two tests:
no day-zero training rows, and the test-row count unchanged.

---

### 7. Why not re-run the k-core after removing those training rows?

Because it would cascade, and could evict the day-zero items themselves — destroying the thing
being held out. The 5-core is a property of the observed corpus; the holdout is an evaluation
device layered on top of it. The damage is bounded and recorded: a handful of users end with
fewer than 3 training interactions.

---

### 8. Why are the day-zero items the newest releases, and why stratified?

"Day-zero" means new, not obscure. But new games are systematically less popular, so an
unstratified newest-400 would measure "can it recommend obscure things" and report it as "can it
recommend new things" — a confound baked into the design.

So: 2,000 newest by release date, 4 popularity bands, 100 from each. Measured band medians
6 · 10 · 21 · 76. Stage 06 reports recall per band, which separates the two explanations rather
than averaging over them.

Items with no description *and* no tags are excluded — the mechanism is
`text → encoder → RQ-VAE → address`, so an item with no text would score at the floor for a
reason unrelated to the claim.

---

### 9. Why is `sequences.parquet` long instead of one row per user with a list?

Three of the four consumers want long: co-visitation needs item pairs (a self-join), the
popularity floor is a `value_counts`, and evaluation needs `(user, target)` filters. Only the
sequential models want lists, and that is one groupby.

A list column in pandas is 158k object-dtype cells each wrapping a small array — slower to load,
several times the memory, and it loses the dictionary/RLE encoding that keeps the file at 12 MB.

There is also a correctness reason: `max_seq_len` becomes a non-destructive predicate
(`rev_position < 50`) rather than a truncation that would drop rows after the 5-core was computed
over them.

`protocol.user_histories()` gives the list form back in one call.

---

### 10. How do you know a downstream stage isn't reading a stale artifact?

Every stage writes `manifest.json` containing the git SHA, the config hash, the seed, the
machine, and **the hashes of the inputs it consumed**. Stage 01's inputs are the four raw file
hashes, computed *before* the compute so a swapped corpus surfaces in 8 seconds rather than 4
minutes.

`manifest.check_inputs` raises `StaleArtifactError` on drift. This matters because the project
runs across three machines and the failure mode there is not a crash — it is training on last
week's embeddings and never finding out.

---

### 11. Why `permutation(...)[:n]` rather than `rng.choice(size=n)` for the subsample?

Because `permutation[:n]` is **nested**: sample(120k) ⊂ sample(160k) ⊂ sample(200k). `choice`
reshuffles for every `n`, so re-tuning the subsample size would change *which* users were in the
data, not just how many — and every metric shift afterwards would be attributed to the size when
the real cause was the swap.

---

### 12. Your config says `expect_items: 14624`. Where did that come from, and isn't it circular?

It comes from the stage itself, which is why it is bootstrapped: run once with the expectations
`null`, read the real numbers out of `stats.json`, write them in, re-run. The config hash changes
and that is correct — a different filter is a different config.

It is not there to validate the first run. It is there so that if the corpus is re-downloaded or
the filter is edited six weeks from now, the run **fails loudly** instead of quietly producing a
different dataset that everything downstream inherits. Tolerance is 2%.

---

### 13. You read a 2 GB CSV on an 8 GB machine. How?

Chunked pandas, 4 M rows at a time, explicit dtypes, 6 of 8 columns. Peak ~110 MB per chunk,
~40 MB surviving.

Not `pyarrow.csv.read_csv` — no row predicate, so it materialises all 41 M rows before you can
filter, which is exactly what needs avoiding. pyarrow is right for *writing* parquet.

Membership testing uses a 14 MB boolean array indexed by user id rather than `Series.isin`, with
a bounds guard because real user ids run above the sampled maximum.

And the biggest win was not an optimisation at all: `users.csv` (193 MB) turned out to reproduce
the per-user counts exactly, so the eligibility pass never touches the 2 GB file.

---

### 14. What would you do differently with more time?

- **Rank day-zero recency by first interaction rather than `date_release`.** 1,975 items have
  reviews predating their release date (Early Access), which slightly muddies "newest".
- **Report per-band day-zero recall with CIs**, since band 3 is heavy-tailed (37 → 2,166
  interactions) and the day-zero eval set is seed-sensitive.
- **Revisit the 160k subsample** once the SFT cost is measured rather than estimated.
- **Check whether `hours` is worth using** as an interaction weight; it is retained in the
  artifact but nothing consumes it yet.
