"""Run from the repo root:  python -m src.features.wealth_index"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.features.build_features import DATA, DIGITAL, ECON

OUT = "data/processed/wealth.parquet"
ASSETS = [c for c in ECON if c.startswith("hh_")]            # non-digital assets only
NOMINAL = ["roof", "wall", "floor_main", "drink_water", "toilet", "building"]
HOUSING = ["electricity"] + NOMINAL


def build_wealth(df):
    assert not set(DIGITAL) & set(ASSETS + HOUSING), "digital item in the wealth index"
    hh = df.drop_duplicates("hhid").set_index("hhid")
    X = pd.get_dummies(hh[ASSETS + HOUSING], columns=NOMINAL, dtype=float).fillna(0)

    train = hh["split"] == "train"                     # fit on training households only
    mu, sd = X[train].mean(), X[train].std()
    keep = sd > 0
    Z = (X.loc[:, keep] - mu[keep]) / sd[keep]
    pca = PCA(n_components=1, random_state=0).fit(Z[train])
    score = pd.Series(pca.transform(Z)[:, 0], index=hh.index)
    if np.corrcoef(score, hh[ASSETS].sum(axis=1))[0, 1] < 0:
        score = -score                                 # higher = wealthier

    cuts = np.quantile(score[train], [0.2, 0.4, 0.6, 0.8])
    out = pd.DataFrame({"wealth": score, "wealth_q": np.digitize(score, cuts) + 1})
    return out.reset_index(), pca.explained_variance_ratio_[0]


if __name__ == "__main__":
    out, var = build_wealth(pd.read_parquet(DATA))
    out.to_parquet(OUT, index=False)
    print(f"households: {len(out):,}   variance explained by PC1: {var:.1%}")
    print(out["wealth_q"].value_counts().sort_index().to_string())