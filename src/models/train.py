"""Run from the repo root:  python -m src.models.train
Options: --quick (10% test run), --trials N (tuning trials per model, default 20)"""
import ast
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from src.evaluation.metrics import scores
from src.features.build_features import encode, get_xy, load
from src.models import baselines, mlp, tree_models
from src.models.tune import reweight, tune, tune_weights

warnings.filterwarnings("ignore")

MODELS = {"majority": baselines.majority, "education_only": baselines.education_only,
          "logreg": baselines.logreg, "rf": tree_models.rf, "xgb": tree_models.xgb, "mlp": mlp.mlp}
TUNED = ["logreg", "rf", "xgb", "mlp"]
RAW = {"majority", "education_only", "xgb", "mlp"}      # models that read the raw columns
PARAMS_CSV = Path("reports/tables/rq2_best_params.csv")


def prep(name, X):
    return X if name in RAW else encode(X).astype("float32")


def balanced(y):
    return compute_sample_weight("balanced", y)


def fit(name, params, Xtr, ytr, Xva=None, yva=None):
    model = MODELS[name](**params)
    X = prep(name, Xtr)
    if name == "xgb":
        model.fit(X, ytr, sample_weight=balanced(ytr), eval_set=[(prep(name, Xva), yva)],
                  sample_weight_eval_set=[balanced(yva)], verbose=False)
    elif name == "mlp":
        model.fit(X, ytr, sample_weight=balanced(ytr), eval_set=(prep(name, Xva), yva))
    else:
        model.fit(X, ytr)
    return model


def proba(name, model, X):
    return model.predict_proba(prep(name, X))


def load_params(path=PARAMS_CSV):
    t = pd.read_csv(path).set_index("model")
    return {m: ast.literal_eval(p) for m, p in t["params"].items()}


def main(quick=False, trials=20):
    tag = "quick_" if quick else ""
    n_trials, frac = (2, 0.5) if quick else (trials, 0.4)
    df = load()
    if quick:
        keep = pd.Series(df["hhid"].unique()).sample(frac=0.1, random_state=0)
        df = df[df["hhid"].isin(keep)]

    Xtr, ytr, _ = get_xy(df, "C", "train")
    Xva, yva, _ = get_xy(df, "C", "val")
    Xte, yte, _ = get_xy(df, "C", "test")
    hh_tr = df.loc[Xtr.index, "hhid"].to_numpy()
    print(f"train {len(Xtr):,}  val {len(Xva):,}  test {len(Xte):,}  trials {n_trials}")

    best, tuning_f1 = {}, {}
    for name in TUNED:
        t = time.time()
        best[name], tuning_f1[name] = tune(name, fit, proba, Xtr, ytr, hh_tr, Xva, yva, n_trials, frac)
        print(f"tuned {name}: val macro-F1 {tuning_f1[name]:.3f}  ({time.time() - t:.0f}s)  {best[name]}")

    out = {"y_val": yva.to_numpy(), "y_test": yte.to_numpy(), "idx_test": Xte.index.to_numpy(),
           "hh_test": df.loc[Xte.index, "hhid"].to_numpy()}
    rows, fitted, weights = [], {}, {}
    for name in MODELS:
        params = best.get(name, {})
        t = time.time()
        model = fit(name, params, Xtr, ytr, Xva, yva)
        t_fit = time.time() - t
        t = time.time()
        p_te = proba(name, model, Xte)
        t_pred = time.time() - t
        p_va = proba(name, model, Xva)
        weights[name] = tune_weights(yva.to_numpy(), p_va)
        out[f"val_{name}"] = reweight(p_va, weights[name]).astype("float32")
        out[f"test_{name}"] = reweight(p_te, weights[name]).astype("float32")
        fitted[name] = model
        rows.append({"model": name, "params": repr(params), "tuning_val_macro_f1": tuning_f1.get(name),
                     "decision_weights": repr(np.round(weights[name], 3).tolist()),
                     "train_seconds": round(t_fit, 1), "predict_seconds_test": round(t_pred, 1)})
        print(f"fitted {name}: test macro-F1 {scores(yte, out[f'test_{name}'])['macro_f1']:.3f}")

    val_f1 = {n: scores(yva, out[f"val_{n}"])["macro_f1"] for n in TUNED}
    winner = max(val_f1, key=val_f1.get)
    print(f"winner on validation macro-F1: {winner}")

    Path("models").mkdir(exist_ok=True)
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table["selected"] = table["model"] == winner
    table.to_csv(PARAMS_CSV.with_name(f"{tag}rq2_best_params.csv"), index=False)
    np.savez_compressed(f"models/{tag}rq2_probs.npz", **out)
    joblib.dump({"name": winner, "model": fitted[winner], "params": best[winner], "weights": weights[winner],
                 "features": list(Xtr.columns), "feature_set": "C"}, f"models/{tag}best_model.joblib", compress=3)


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 20
    main(quick="--quick" in sys.argv, trials=n)