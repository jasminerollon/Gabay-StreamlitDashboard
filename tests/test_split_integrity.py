import pandas as pd

from src.features.build_features import DATA, subset

df = pd.read_parquet(DATA)


def test_each_household_in_one_split():
    assert (df.groupby("hhid")["split"].nunique() == 1).all()


def test_split_sizes():
    share = df["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.01
    assert abs(share["val"] - 0.15) < 0.01
    assert abs(share["test"] - 0.15) < 0.01


def test_class_shares_similar_across_splits():
    shares = pd.crosstab(df["split"], df["fllevel"], normalize="index")
    assert (shares.max() - shares.min()).max() < 0.01


def test_province_holdout_is_separate():
    train, test = subset(df, "prov_train"), subset(df, "prov_test")
    assert not set(train["prv"]) & set(test["prv"])


def test_no_duplicate_people():
    assert not df.duplicated(["hhid", "lno"]).any()