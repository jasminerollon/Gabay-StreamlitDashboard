import pandas as pd

from src.evaluation.compare import PRETTY
from src.evaluation.metrics import KEYS, add_ci, boot_diff, boot_scores, scores
from src.features.build_features import get_xy
from src.models.train import fit, proba
from src.models.tune import reweight, tune_weights

SETS = {"A: demographics + education": ("A", []),
        "B: A + economic": ("B", []),
        "C: B + digital": ("C", []),
        "C without education": ("C", ["educ"])}
PAIRS = [("A: demographics + education", "B: A + economic"), ("B: A + economic", "C: B + digital"),
         ("A: demographics + education", "C: B + digital"), ("C without education", "C: B + digital")]


def fit_predict(name, params, Xtr, ytr, Xva, yva, Xte):
    """Fit, tune the class multipliers on validation, return reweighted test probabilities."""
    model = fit(name, params, Xtr, ytr, Xva, yva)
    w = tune_weights(yva.to_numpy(), proba(name, model, Xva))
    return reweight(proba(name, model, Xte), w)


def feature_set_runs(df, name, params, probs_c):
    """Test-set probabilities of one model type trained on each feature set."""
    runs = {}
    for label, (fs, drop) in SETS.items():
        if fs == "C" and not drop:
            runs[label] = probs_c
            continue
        Xtr, ytr, _ = get_xy(df, fs, "train")
        Xva, yva, _ = get_xy(df, fs, "val")
        Xte, _, _ = get_xy(df, fs, "test")
        Xtr, Xva, Xte = (X.drop(columns=drop) for X in (Xtr, Xva, Xte))
        runs[label] = fit_predict(name, params, Xtr, ytr, Xva, yva, Xte)
    return runs


def feature_set_tables(y, hh, runs, reps=100):
    scores_t = pd.DataFrame([{"feature_set": k, **add_ci(scores(y, p), boot_scores(y, p, hh, reps))}
                             for k, p in runs.items()]).set_index("feature_set")
    rows = []
    for a, b in PAIRS:
        d = boot_diff(y, runs[a], runs[b], hh, reps)
        sa, sb = scores(y, runs[a]), scores(y, runs[b])
        row = {"comparison": f"{b} minus {a}"}
        for k in KEYS:
            row[k] = sb[k] - sa[k]
            row[k + "_lo"], row[k + "_hi"] = d[k].quantile([0.025, 0.975])
        rows.append(row)
    return scores_t, pd.DataFrame(rows).set_index("comparison")


def province_holdout(df, params, names, reps=50):
    Xtr, ytr, _ = get_xy(df, "C", "prov_train")
    Xva, yva, _ = get_xy(df, "C", "prov_val")
    Xte, yte, _ = get_xy(df, "C", "prov_test")
    hh = df.loc[Xte.index, "hhid"].to_numpy()
    rows = []
    for n in names:
        p = fit_predict(n, params.get(n, {}), Xtr, ytr, Xva, yva, Xte)
        rows.append({"model": PRETTY[n], **add_ci(scores(yte, p), boot_scores(yte, p, hh, reps))})
    return pd.DataFrame(rows).set_index("model")