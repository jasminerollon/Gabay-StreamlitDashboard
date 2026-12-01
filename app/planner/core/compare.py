"""Comparisons between areas (pure functions, unit-tested).

Regional estimates come from PSU clusters nested within regions, so two regions' estimates
are independent and the variance of their difference is the sum of their variances.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

Z95 = 1.959964


@dataclass(frozen=True)
class Difference:
    a: str
    b: str
    diff: float        # rate_a - rate_b, percentage points
    lo: float
    hi: float

    @property
    def significant(self) -> bool:
        return self.lo > 0 or self.hi < 0

    @property
    def verdict(self) -> str:
        if not self.significant:
            return "Not distinguishable"
        return f"{self.a if self.diff > 0 else self.b} is higher"


def rate_difference(a: str, rate_a: float, half_a: float, b: str, rate_b: float, half_b: float) -> Difference:
    """95% CI for rate_a - rate_b from each estimate's 95% CI half-width (independent estimates)."""
    se = np.hypot(half_a / Z95, half_b / Z95)
    diff = rate_a - rate_b
    return Difference(a, b, diff, diff - Z95 * se, diff + Z95 * se)


def pairwise(d: pd.DataFrame) -> pd.DataFrame:
    """All pairs of the given areas. Expects columns area, rate, rate_lo, rate_hi."""
    rows = []
    for (_, x), (_, y) in combinations(d.iterrows(), 2):
        if x["rate"] < y["rate"]:
            x, y = y, x                      # list the higher-rate area first
        r = rate_difference(x["area"], x["rate"], (x["rate_hi"] - x["rate_lo"]) / 2,
                            y["area"], y["rate"], (y["rate_hi"] - y["rate_lo"]) / 2)
        rows.append({"Area A": r.a, "Area B": r.b, "Difference (pts)": round(r.diff, 1),
                     "95% CI": f"{r.lo:+.1f} to {r.hi:+.1f}", "Verdict": r.verdict,
                     "_significant": r.significant})
    return pd.DataFrame(rows)


def quadrant(rate: float, headcount: float, rate_cut: float, count_cut: float) -> str:
    high_rate, many = rate >= rate_cut, headcount >= count_cut
    if high_rate and many:
        return "High rate · many people"
    if high_rate:
        return "High rate · fewer people"
    if many:
        return "Lower rate · many people"
    return "Lower rate · fewer people"
