import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def ece(y, p, bins=10):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)) - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def calibrate_below(y_val, p_val, y_test, p_test):
    """Risk of being below functional literacy, before and after isotonic calibration (fitted on validation)."""
    raw_val, raw_test = 1 - p_val[:, 3], 1 - p_test[:, 3]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_val, y_val < 3)
    return raw_test, iso.predict(raw_test), iso


def calibration_table(y_test, raw, cal):
    below = (np.asarray(y_test) < 3).astype(int)
    return pd.DataFrame({"brier": [brier_score_loss(below, raw), brier_score_loss(below, cal)],
                         "ece": [ece(below, raw), ece(below, cal)]}, index=["Raw model output", "After calibration"])


def plot_calibration(y_test, raw, cal, path):
    below = (np.asarray(y_test) < 3).astype(int)
    fig, ax = plt.subplots(figsize=(5, 5))
    for s, label in [(raw, "Raw model output"), (cal, "After calibration")]:
        frac, mean = calibration_curve(below, s, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    ax.set_xlabel("Predicted risk of being below functional literacy")
    ax.set_ylabel("Observed share below functional literacy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)