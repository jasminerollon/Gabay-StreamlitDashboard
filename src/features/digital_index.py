"""Run from the repo root:  python -m src.features.digital_index"""
import pandas as pd

from src.features.build_features import DATA, DIGITAL

OUT = "data/processed/digital.parquet"
HH_DIGITAL = [c for c in DIGITAL if c.startswith("hh_")]   # smartphone, tablet, PC, internet, ...


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var())


def build_digital(df):
    hh = df.drop_duplicates("hhid").set_index("hhid")
    return hh[HH_DIGITAL].sum(axis=1).rename("digital_access").reset_index()   # 0-8 items owned


if __name__ == "__main__":
    df = pd.read_parquet(DATA)
    out = build_digital(df)
    out.to_parquet(OUT, index=False)
    print(f"households: {len(out):,}")
    print(out["digital_access"].value_counts().sort_index().to_string())
    skills = df[[c for c in df if c.startswith("dskill_") and c != "dskill_score"]]
    print(f"\nCronbach alpha, household items: {cronbach_alpha(df.drop_duplicates('hhid')[HH_DIGITAL]):.2f}")
    print(f"Cronbach alpha, 22 skill items (internet users): {cronbach_alpha(skills):.2f}")