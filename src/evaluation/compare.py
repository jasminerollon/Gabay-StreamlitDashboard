import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.evaluation.metrics import LEVELS, add_ci, boot_scores, scores

PRETTY = {"majority": "Majority class", "education_only": "Education only (LR)",
          "logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP"}
BLUE = "#4C72B0"


def comparison_table(probs, names, reps=100):
    y, hh = probs["y_test"], probs["hh_test"]
    rows = []
    for n in names:
        p = probs[f"test_{n}"]
        row = add_ci(scores(y, p), boot_scores(y, p, hh, reps))
        row["val_macro_f1"] = scores(probs["y_val"], probs[f"val_{n}"])["macro_f1"]
        rows.append({"model": PRETTY[n], **row})
    return pd.DataFrame(rows).set_index("model")


def plot_dots(t, keys, labels, path, width=4.5):
    fig, axes = plt.subplots(1, len(keys), figsize=(width * len(keys), 3.8), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, k, label in zip(np.atleast_1d(axes), keys, labels):
        ax.errorbar(t[k], y, xerr=[t[k] - t[k + "_lo"], t[k + "_hi"] - t[k]], fmt="o", capsize=3, color=BLUE)
        ax.set_yticks(y, t.index)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig


def plot_per_class(t, path):
    r = t[[f"recall_{k}" for k in range(4)]]
    r.columns = LEVELS
    ax = r.T.plot.bar(figsize=(9, 4), rot=15, width=0.85)
    ax.set_ylabel("Recall (test set)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=200)


def per_class_table(y, proba):
    p, r, f, s = precision_recall_fscore_support(y, proba.argmax(1), labels=[0, 1, 2, 3], zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=LEVELS)


def plot_confusion(y, proba, path, title):
    counts = pd.DataFrame(confusion_matrix(y, proba.argmax(1), labels=[0, 1, 2, 3]), index=LEVELS, columns=LEVELS)
    share = counts.div(counts.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), LEVELS, rotation=25, ha="right")
    ax.set_yticks(range(4), LEVELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{share.iloc[i, j]:.0%}", ha="center", va="center",
                    color="white" if share.iloc[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return counts


def plot_holdout(standard, holdout, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(holdout))[::-1]
    for t, off, label, color in [(standard.loc[holdout.index], 0.15, "Standard test set", BLUE),
                                 (holdout, -0.15, "Unseen provinces", "#DD8452")]:
        ax.errorbar(t["macro_f1"], y + off, xerr=[t["macro_f1"] - t["macro_f1_lo"], t["macro_f1_hi"] - t["macro_f1"]],
                    fmt="o", capsize=3, label=label, color=color)
    ax.set_yticks(y, holdout.index)
    ax.set_xlabel("Macro-F1")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)