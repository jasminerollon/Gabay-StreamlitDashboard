"""Run from the repo root:  python -m src.export.export_app_artifacts
Writes the files the app needs to app/artifacts/."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import openpyxl
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.features.build_features import CATEGORICAL, load
from src.models.tune import reweight

OUT = Path("app/artifacts")
DICTIONARY = Path("data/raw/flemms_2024_v1_metadata(dictionary).xlsx")
LEVELS = ["Illiterate", "Low-literate", "Basic, not functional", "Functional"]
DICT_NAME = {"sex": "SEX_F2", "age": "AGE_F2", "educ": "HGC_LEVEL"}      # other columns: same name, upper case
LABEL = {"sex": "Sex", "age": "Age", "educ": "Highest education level", "reg": "Region",
         "dskill_score": "Digital skill score (0-22)", "internet": "Used the internet in the past 3 months"}


def read_dictionary():
    """Variable labels and answer labels from the PSA data dictionary (empty if the file is missing)."""
    if not DICTIONARY.exists():
        return {}, {}
    wb = openpyxl.load_workbook(DICTIONARY, read_only=True)
    names = {}
    for r in wb["flemms_puf_2024_v1_dictionary"].iter_rows(values_only=True):
        if r[4] and r[4] not in names:
            names[r[4]] = re.sub(r"^Q?\d+[a-z]?\.\s*", "", str(r[5]))
    values, var = {}, None
    for r in wb["flemms_puf_2024_v1_valueset"].iter_rows(values_only=True):
        if r[0]:
            name = r[0][:-4] if r[0].endswith("_VS1") else None
            var = name if name not in values else None
            if var:
                values[var] = {}
        elif var and r[3] is not None and r[2]:
            code = int(r[3])
            label = re.sub(rf"^\s*{code}\s*[-–]?\s*", "", str(r[2])).strip()
            values[var][code] = label.capitalize() if label.isupper() else label
    return names, values


def feature_entry(df, col, names, values):
    dict_name = DICT_NAME.get(col, col.upper())
    entry = {"name": col, "label": LABEL.get(col) or names.get(dict_name, col)}
    s = df[col].dropna()
    if col in CATEGORICAL or col == "educ":
        codes = sorted(df[col].fillna(-1).astype(int).unique())
        answers = values.get(dict_name, {})
        entry["type"] = "categorical" if col in CATEGORICAL else "ordinal"
        options = [{"code": int(c), "label": "Missing" if c == -1 else answers.get(c, str(c))} for c in codes]
        counts = pd.Series([o["label"] for o in options]).value_counts()
        for o in options:
            if counts[o["label"]] > 1:
                o["label"] += f" (code {o['code']})"
        entry["options"] = options
    elif set(s.unique()) <= {0, 1}:
        entry["type"] = "binary"
        entry["options"] = [{"code": 1, "label": "Yes"}, {"code": 0, "label": "No"}]
    else:
        entry.update({"type": "numeric", "min": float(s.min()), "max": float(s.max())})
    return entry


def predict(bundle, rows):
    """The scoring recipe for the app: raw survey columns in, class probabilities and calibrated risk out."""
    X = rows[bundle["features"]].fillna(-1).copy()
    for c in bundle["categories"]:
        X[c] = pd.Categorical(X[c].astype(int), categories=bundle["categories"][c])
    p = reweight(bundle["model"].predict_proba(X), bundle["weights"])
    return p, bundle["calibrator"].predict(1 - p[:, 3])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    saved = joblib.load("models/best_model.joblib")
    probs = np.load("models/rq2_probs.npz")
    name, features = saved["name"], saved["features"]

    calibrator = IsotonicRegression(out_of_bounds="clip").fit(1 - probs[f"val_{name}"][:, 3], probs["y_val"] < 3)
    bundle = {"model": saved["model"], "weights": saved["weights"], "calibrator": calibrator,
              "features": features, "levels": LEVELS,
              "categories": {c: sorted(df[c].fillna(-1).astype(int).unique()) for c in CATEGORICAL if c in features}}
    joblib.dump(bundle, OUT / "model.joblib", compress=3)

    names, values = read_dictionary()
    schema = {"model": name, "levels": LEVELS, "missing_code": -1,
              "decision_weights": [round(float(w), 3) for w in saved["weights"]],
              "features": [feature_entry(df, c, names, values) for c in features]}
    (OUT / "feature_schema.json").write_text(json.dumps(schema, indent=2))

    regional = pd.read_csv("reports/tables/rq1_regional.csv")
    keep = ["reg", "region", "n", "population", "lvl0_pct", "lvl1_pct", "lvl2_pct", "lvl3_pct",
            "below_functional_pct", "below_functional_ci", "below_functional_count", "rank_rate", "rank_headcount"]
    regional[keep].round(2).to_csv(OUT / "area_estimates.csv", index=False)

    test = df[df["split"] == "test"].sample(500, random_state=0)
    test[features + ["fllevel"]].to_csv(OUT / "sample_unseen_data.csv", index=False)

    pos = pd.Index(probs["idx_test"]).get_indexer(test.index)
    p, _ = predict(bundle, test)
    assert np.allclose(p, probs[f"test_{name}"][pos], atol=1e-4), "app recipe does not match the saved predictions"
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}; recipe check passed on {len(test)} test rows")


if __name__ == "__main__":
    main()