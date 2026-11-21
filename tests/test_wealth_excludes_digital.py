import pandas as pd

from src.features.build_features import DIGITAL
from src.features.wealth_index import ASSETS, HOUSING, OUT


def test_wealth_index_has_no_digital_items():
    assert not set(DIGITAL) & set(ASSETS + HOUSING)


def test_one_wealth_score_per_household():
    w = pd.read_parquet(OUT)
    assert w["hhid"].is_unique and w["wealth"].notna().all()