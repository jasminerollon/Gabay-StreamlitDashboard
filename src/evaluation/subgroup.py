import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.weighted_estimates import REGIONS
from src.evaluation.metrics import scores

GROUPS = {"Sex": ("sex", {1: "Male", 2: "Female"}),
          "Area": ("urbanity", {1: "Urban", 2: "Rural"}),
          "Region": ("reg", REGIONS)}


def subgroup_table(test_df, y, proba, min_n=300):
    y = np.asarray(y)
    rows = []
    for label, (col, names) in GROUPS.items():
        for val, name in names.items():
            idx = np.flatnonzero((test_df[col] == val).to_numpy())
            if len(idx) < min_n:
                continue
            try:
                s = scores(y[idx], proba[idx])
            except ValueError:
                continue
            rows.append({"group": label, "subgroup": name, "n": len(idx), "macro_f1": s["macro_f1"],
                         "auc_macro": s["auc_macro"], "recall_top30_below": s["recall_top30_below"],
                         "pct_below_functional": 100 * (y[idx] < 3).mean()})
    return pd.DataFrame(rows)


def plot_subgroups(t, overall_f1, path):
    t = t.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(t) + 1.2))
    ax.scatter(t["macro_f1"], t["subgroup"], color="#4C72B0")
    ax.axvline(overall_f1, linestyle="--", color="gray", label="All test persons")
    ax.set_xlabel("Macro-F1 (test set)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)