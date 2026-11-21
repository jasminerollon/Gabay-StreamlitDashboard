import pandas as pd

from src.data.clean import LEAKAGE
from src.features.build_features import DATA, FEATURE_SETS

BANNED = {c.lower() for c in LEAKAGE} | {"fllevel", "below_functional", "weight", "split", "prov_holdout"}


def test_feature_sets_have_no_label_columns():
    for name, cols in FEATURE_SETS.items():
        assert not BANNED & set(cols), f"feature set {name} contains a banned column"


def test_analysis_file_has_no_leakage_columns():
    df = pd.read_parquet(DATA)
    assert not {c.lower() for c in LEAKAGE} & set(df.columns)


def test_feature_columns_exist():
    df = pd.read_parquet(DATA)
    for cols in FEATURE_SETS.values():
        assert set(cols) <= set(df.columns)