import pandas as pd

DATA = "data/processed/analysis.parquet"

DEMOG = ["age", "sex", "educ", "reg", "urbanity"]

ECON = ["beneficiary_4ps", "electricity", "building", "roof", "wall", "floor_main", "tenure",
        "drink_water", "toilet", "work", "work_class", "work_type_major",
        "hh_ref", "hh_aircon", "hh_washing", "hh_oven", "hh_radio", "hh_anatv", "hh_digitv",
        "hh_audio", "hh_landline", "hh_basicphone", "hh_car", "hh_van", "hh_jeep", "hh_truck",
        "hh_motor", "hh_ebike", "hh_tricycle", "hh_bike", "hh_pedicab", "hh_mboat", "hh_nboat",
        "hh_tractor", "hh_animal"]

DIGITAL = ["internet", "dskill_score", "hh_smartphone", "hh_tablet", "hh_pc", "hh_cabnet",
           "hh_nocabnet", "hh_mobsub", "hh_vstream", "hh_mstream"]

FEATURE_SETS = {"A": DEMOG, "B": DEMOG + ECON, "C": DEMOG + ECON + DIGITAL}

# nominal codes (no natural order); everything else is numeric, binary or ordinal
CATEGORICAL = ["sex", "reg", "urbanity", "building", "roof", "wall", "floor_main", "tenure",
               "drink_water", "toilet", "work_class", "work_type_major"]


def load():
    return pd.read_parquet(DATA)


def subset(df, name):
    if name in ("train", "val", "test"):
        return df[df["split"] == name]
    if name == "prov_train":                       # province hold-out experiment
        return df[(df["split"] == "train") & ~df["prov_holdout"]]
    if name == "prov_val":
        return df[(df["split"] == "val") & ~df["prov_holdout"]]
    if name == "prov_test":
        return df[df["prov_holdout"]]
    raise ValueError(name)


def get_xy(df, feature_set, name):
    """Returns X, y (literacy level 0-3) and survey weights for one subset.
    Missing values are coded -1; categorical columns get a fixed category set."""
    d = subset(df, name)
    X = d[FEATURE_SETS[feature_set]].fillna(-1).copy()
    for c in CATEGORICAL:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(int), categories=sorted(df[c].fillna(-1).astype(int).unique()))
    return X, d["fllevel"].astype(int), d["weight"]


def encode(X):
    """One-hot encoding for models that need numeric input (LR, MLP, random forest)."""
    return pd.get_dummies(X, columns=[c for c in CATEGORICAL if c in X], dtype=float)


def with_indices(df):
    """Adds the household wealth and digital access indices (run the two index scripts first)."""
    for name in ("wealth", "digital"):
        idx = pd.read_parquet(f"data/processed/{name}.parquet")
        df = df.merge(idx, on="hhid", how="left", validate="many_to_one")
    return df