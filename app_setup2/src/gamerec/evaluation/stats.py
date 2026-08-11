"""Is the difference real, or is it noise?

Two questions, two tools, and they answer different things:

- **A bootstrap CI** says how precisely we know a number. It is about the size
  of an effect.
- **A paired Wilcoxon** says whether a difference is distinguishable from
  chance. It is about the existence of an effect.

Reporting only the second is how projects claim wins that are 0.3% and inside
the noise. Reporting only the first leaves "is it real" unanswered. The rule in
`02_CLAIMS.md` needs both, so both are here.

**A caution that matters at our scale.** With 158,685 paired users, a p-value
is nearly free — a difference of 0.001 NDCG will clear p < 0.05 comfortably
while meaning nothing. At this n, **the confidence interval is the informative
output and the p-value is a floor, not the finding.** Report the effect size
first and the p-value second.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

# The bootstrap resample index matrix is n_samples x n_users, which at
# 1,000 x 158,685 would be 1.2 GB. Chunking keeps it under 100 MB on a machine
# that also has to hold the artifact.
_CHUNK = 50


@dataclass(frozen=True, slots=True)
class Estimate:
    """A metric with the precision we actually know it to."""

    mean: float
    ci_low: float
    ci_high: float
    n: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return f"{self.mean:.4f} [{self.ci_low:.4f}, {self.ci_high:.4f}]"


@dataclass(frozen=True, slots=True)
class Comparison:
    """One lane against another, on one metric."""

    split: str
    metric: str
    lane_a: str
    lane_b: str
    mean_a: float
    mean_b: float
    diff: float
    diff_ci_low: float
    diff_ci_high: float
    p_value: float
    n_pairs: int
    n_ties: int

    @property
    def significant(self) -> bool:
        """p < 0.05 **and** the interval excludes zero. Both, deliberately."""
        return self.p_value < 0.05 and (self.diff_ci_low > 0) == (self.diff_ci_high > 0)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "significant": self.significant}


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Estimate:
    """Percentile bootstrap CI for the mean of per-user scores.

    Resamples **users**, not interactions — the users are the independent
    observations, and resampling rows would treat one user's 185 temporal
    targets as 185 independent facts about the model.
    """
    values = np.asarray(values, dtype="float64")
    n = len(values)
    if n == 0:
        return Estimate(mean=0.0, ci_low=0.0, ci_high=0.0, n=0)

    rng = np.random.default_rng(seed)
    means = np.empty(n_samples)
    for start in range(0, n_samples, _CHUNK):
        size = min(_CHUNK, n_samples - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = values[idx].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return Estimate(mean=float(values.mean()), ci_low=float(low), ci_high=float(high), n=n)


def compare(
    a: np.ndarray,
    b: np.ndarray,
    *,
    metric: str,
    lane_a: str,
    lane_b: str,
    split: str = "",
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Comparison:
    """Paired comparison of two lanes over the same users.

    `a` and `b` must be aligned per-user scores from the **same** `EvalTask` —
    element *i* is the same user in both. Comparing unaligned vectors is a
    category error the pairing cannot detect, so the caller must not do it.

    The Wilcoxon is paired and signed-rank, with scipy's default handling of
    zero differences (dropped). Dropping them is correct: users where both
    lanes scored identically — usually both missing — carry no evidence about
    which lane is better, and counting them would dilute the test toward "no
    difference" regardless of the truth. The number dropped is reported as
    `n_ties` so that dilution is visible rather than assumed.
    """
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        raise ValueError(f"unpaired score vectors: {a.shape} vs {b.shape}")

    diff = a - b
    n_ties = int((diff == 0).sum())

    if n_ties == len(diff):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)

    ci = bootstrap_ci(diff, n_samples=n_samples, confidence=confidence, seed=seed)
    return Comparison(
        split=split,
        metric=metric,
        lane_a=lane_a,
        lane_b=lane_b,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=ci.mean,
        diff_ci_low=ci.ci_low,
        diff_ci_high=ci.ci_high,
        p_value=p_value,
        n_pairs=len(diff),
        n_ties=n_ties,
    )
