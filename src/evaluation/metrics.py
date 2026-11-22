import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, recall_score, roc_auc_score)

LEVELS = ["Illiterate", "Low-literate", "Basic, not functional", "Functional"]
KEYS = ["macro_f1", "auc_macro", "kappa_qw", "recall_top30_below"]


def recall_at_top(below, score, frac=0.3):
    """Share of below-functional people found among the top `frac` highest-risk scores."""
    top = np.argsort(-score, kind="stable")[: int(frac * len(score))]
    return below[top].sum() / below.sum()


def scores(y, proba):
    y = np.asarray(y)
    pred = proba.argmax(1)
    out = {"macro_f1": f1_score(y, pred, average="macro"),
           "accuracy": accuracy_score(y, pred),
           "balanced_accuracy": balanced_accuracy_score(y, pred),
           "kappa_qw": cohen_kappa_score(y, pred, weights="quadratic"),
           "auc_macro": roc_auc_score(y, proba, multi_class="ovr"),
           "brier": ((proba - np.eye(4)[y]) ** 2).sum(1).mean(),
           "recall_top30_below": recall_at_top(y < 3, 1 - proba[:, 3])}
    for k, r in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)):
        out[f"recall_{k}"] = r
    return out


def draws(hhid, reps=100, seed=0):
    """Row indices of bootstrap samples that resample whole households."""
    hhid = np.asarray(hhid)
    order = np.argsort(hhid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(hhid[order])) + 1)
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        yield np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def boot_scores(y, proba, hhid, reps=100, seed=0):
    y = np.asarray(y)
    return pd.DataFrame([scores(y[i], proba[i]) for i in draws(hhid, reps, seed)])


def boot_diff(y, proba_a, proba_b, hhid, reps=100, seed=0):
    """Metric differences (b minus a) on the same household resamples."""
    y = np.asarray(y)
    rows = []
    for i in draws(hhid, reps, seed):
        sa, sb = scores(y[i], proba_a[i]), scores(y[i], proba_b[i])
        rows.append({k: sb[k] - sa[k] for k in KEYS})
    return pd.DataFrame(rows)


def add_ci(point, boot, keys=KEYS):
    row = dict(point)
    for k in keys:
        row[k + "_lo"], row[k + "_hi"] = boot[k].quantile([0.025, 0.975])
    return row