"""Prediction, risk tiers and per-profile explanations.

All model logic lives in ``src.export.export_app_artifacts.predict`` so the app applies
exactly the preprocessing used in development. This module only wraps it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TIERS
from .schema import Feature


def _export_module():
    import src.export.export_app_artifacts as m
    return m


def predict(bundle, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (4-class probabilities [n, 4], calibrated below-functional risk [n])."""
    probs, risk = _export_module().predict(bundle, rows)
    return np.asarray(probs, dtype=float), np.asarray(risk, dtype=float).ravel()


def tier(risk: np.ndarray, lo: float, hi: float) -> np.ndarray:
    risk = np.asarray(risk, dtype=float)
    return np.where(risk >= hi, TIERS[2], np.where(risk >= lo, TIERS[1], TIERS[0]))


def class_multipliers(bundle) -> np.ndarray:
    m = np.ones(4)
    if isinstance(bundle, dict):
        for k in ("multipliers", "class_multipliers", "mult"):
            if k in bundle:
                v = np.asarray(bundle[k], dtype=float).ravel()
                m[: min(3, len(v))] = v[:3]       # level 3 (functional) is fixed at 1
                break
    return m


def predicted_level(bundle, probs: np.ndarray) -> np.ndarray:
    """Apply validation-tuned class decision multipliers, renormalize, take argmax."""
    p = np.asarray(probs, dtype=float) * class_multipliers(bundle)
    p = p / p.sum(1, keepdims=True).clip(min=1e-12)
    return p.argmax(1)


# ----------------------------------------------------------------- explanations
@dataclass
class Explanation:
    table: pd.DataFrame          # columns: feature, label, value, effect  (effect > 0 raises risk)
    method: str                  # human-readable description
    unit: str                    # "pts" (risk percentage points) or "log-odds"


def _from_hook(bundle, row: pd.DataFrame) -> np.ndarray | None:
    hook = getattr(_export_module(), "explain", None)
    if hook is None:
        return None
    out = hook(bundle, row)
    arr = np.asarray(out.values if isinstance(out, pd.DataFrame) else out, dtype=float)
    return arr.reshape(-1)[: row.shape[1]]


def _from_xgboost(bundle, row: pd.DataFrame) -> np.ndarray | None:
    """XGBoost exact tree SHAP (pred_contribs) on the 'functional' logit, sign-flipped to risk."""
    if not isinstance(bundle, dict):
        return None
    model = bundle.get("model") or bundle.get("estimator")
    prep = bundle.get("preprocessor") or bundle.get("transform")
    if model is None or not hasattr(model, "get_booster"):
        return None
    import xgboost as xgb
    X = prep.transform(row) if hasattr(prep, "transform") else (prep(row) if callable(prep) else row)
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=row.columns)
    if list(X.columns) != list(row.columns):         # one-hot etc.: cannot map back 1:1
        return None
    contrib = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    contrib = np.asarray(contrib)
    functional = contrib[0, 3, :-1] if contrib.ndim == 3 else contrib[0, :-1]
    return -functional


def _occlusion(bundle, row: pd.DataFrame, feats: list[Feature]) -> tuple[np.ndarray, np.ndarray]:
    answered = [f.name for f in feats if not pd.isna(row.iloc[0][f.name])]
    batch = pd.concat([row] + [row.assign(**{n: np.nan}) for n in answered], ignore_index=True)
    _, risk = predict(bundle, batch)
    effect = np.zeros(len(feats))
    idx = {f.name: i for i, f in enumerate(feats)}
    for j, n in enumerate(answered, start=1):
        effect[idx[n]] = risk[0] - risk[j]
    return effect * 100, risk


def explain(bundle, row: pd.DataFrame, feats: list[Feature], top: int = 3) -> Explanation:
    effect, method, unit = None, "", "pts"
    for fn, label in ((_from_hook, "SHAP values exported with the model"),
                      (_from_xgboost, "XGBoost tree SHAP on the functional-literacy log-odds")):
        try:
            effect = fn(bundle, row)
        except Exception:      # explanation must never break scoring
            effect = None
        if effect is not None and len(effect) == len(feats):
            method, unit = label, "log-odds"
            break
        effect = None
    if effect is None:
        effect, _ = _occlusion(bundle, row, feats)
        method = "occlusion (risk change when the answer is left blank); used when SHAP is unavailable"

    tbl = pd.DataFrame({
        "feature": [f.name for f in feats],
        "label": [f.label for f in feats],
        "value": [f.display(row.iloc[0][f.name]) for f in feats],
        "effect": effect,
    })
    tbl = tbl[tbl["effect"].abs() > 1e-9]
    tbl = tbl.reindex(tbl["effect"].abs().sort_values(ascending=False).index).head(top)
    return Explanation(tbl.reset_index(drop=True), method, unit)
