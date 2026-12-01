"""Rank uncertainty from 95% confidence intervals (pure functions, unit-tested)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_intervals(est: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> pd.DataFrame:
    """For each area (descending by estimate) return rank, plausible rank range and overlap count.

    best rank  = 1 + number of areas whose CI lies entirely above this one
    worst rank = n - number of areas whose CI lies entirely below this one
    overlaps   = number of other areas whose CI overlaps this one (rank not separable from them)
    """
    est, lo, hi = (np.asarray(a, dtype=float) for a in (est, lo, hi))
    n = len(est)
    above = (lo[None, :] > hi[:, None]).sum(1)      # j entirely above i
    below = (hi[None, :] < lo[:, None]).sum(1)      # j entirely below i
    overlap = ((lo[None, :] <= hi[:, None]) & (hi[None, :] >= lo[:, None])).sum(1) - 1
    order = (-est).argsort(kind="stable").argsort() + 1
    return pd.DataFrame({
        "rank": order,
        "best": 1 + above,
        "worst": n - below,
        "overlaps": overlap,
    })


def rank_label(best: int, worst: int) -> str:
    return str(best) if best == worst else f"{best}–{worst}"
