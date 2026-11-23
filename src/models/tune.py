import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler

SPACE = {
    "logreg": {"C": [0.01, 0.1, 1, 10]},
    "rf": {"max_depth": [12, 16, 20], "min_samples_leaf": [20, 50, 100], "max_features": ["sqrt", 0.3]},
    "xgb": {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [4, 6, 8, 10], "subsample": [0.7, 0.9],
            "colsample_bytree": [0.3, 0.5, 0.8], "min_child_weight": [1, 10, 30],
            "reg_lambda": [1, 10], "gamma": [0, 1]},
    "mlp": {"hidden": [(128, 64), (256, 128, 64)], "dropout": [0.1, 0.3], "lr": [1e-3, 3e-3],
            "weight_decay": [1e-5, 1e-4]},
}


def tune(name, fit, proba, Xtr, ytr, hh_tr, Xva, yva, n_trials=20, frac=0.4, seed=0):
    """Random search on a household subsample of train; picks the best macro-F1 on validation."""
    rng = np.random.default_rng(seed)
    hh = np.unique(hh_tr)
    keep = np.isin(hh_tr, rng.choice(hh, int(frac * len(hh)), replace=False))
    Xs, ys = Xtr[keep], ytr[keep]
    size = int(np.prod([len(v) for v in SPACE[name].values()]))
    best = (-1.0, {})
    for params in ParameterSampler(SPACE[name], min(n_trials, size), random_state=seed):
        model = fit(name, params, Xs, ys, Xva, yva)
        f1 = f1_score(yva, proba(name, model, Xva).argmax(1), average="macro")
        if f1 > best[0]:
            best = (f1, params)
    return best[1], best[0]


def tune_weights(y, proba, rounds=3):
    """Class multipliers (level 3 fixed at 1) that maximise macro-F1 on validation."""
    w = np.ones(4)
    best = f1_score(y, proba.argmax(1), average="macro")
    for _ in range(rounds):
        for k in range(3):
            for g in np.exp(np.linspace(-1.5, 1.5, 31)):
                trial = w.copy()
                trial[k] = g
                f1 = f1_score(y, (proba * trial).argmax(1), average="macro")
                if f1 > best:
                    best, w = f1, trial
    return w


def reweight(proba, w):
    q = proba * w
    return q / q.sum(axis=1, keepdims=True)