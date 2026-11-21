"""Run from the repo root:  python -m src.data.splits"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.clean import LEAKAGE, clean
from src.data.load_merge import FILES, RAW, merge_files

OUT = Path("data/processed")
FIG = Path("reports/figures")
TAB = Path("reports/tables")
SEED = 42
LEVELS = ["Illiterate", "Low-literate", "Basic, not functional", "Functional"]


def add_splits(df):
    rng = np.random.default_rng(SEED)

    # 70/15/15 split by household, so members of one household never straddle sets
    hh = df["hhid"].unique()
    rank = pd.Series(rng.permutation(len(hh)) / len(hh), index=hh)
    r = df["hhid"].map(rank)
    df["split"] = np.select([r < 0.70, r < 0.85], ["train", "val"], "test")

    # ~15% of provinces held out for the "unseen province" robustness check:
    # train on split == "train" & ~prov_holdout, evaluate on prov_holdout
    provs = df["prv"].unique()
    held = rng.choice(provs, size=round(0.15 * len(provs)), replace=False)
    df["prov_holdout"] = df["prv"].isin(held)
    return df


def cohort_counts():
    r = pd.read_csv(RAW / FILES["rtf2"], usecols=["AGE_F2", "FLLEVEL"], dtype=str)
    r = r.apply(pd.to_numeric, errors="coerce")
    aged = r["AGE_F2"].between(10, 64)
    valid = aged & r["FLLEVEL"].isin([0, 1, 2, 3])
    return pd.Series({"All persons in survey file": len(r), "Aged 10-64": aged.sum(),
                      "With valid literacy level": valid.sum()}, name="n")


def save_outputs(df):
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    cohort = cohort_counts()
    cohort.rename_axis("stage").to_csv(TAB / "data_cohort_selection.csv")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(cohort.index[::-1], cohort.values[::-1], color="#4C72B0")
    for i, v in enumerate(cohort.values[::-1]):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_xlim(0, cohort.max() * 1.2)
    ax.set_xlabel("Persons")
    fig.tight_layout()
    fig.savefig(FIG / "data_cohort_selection.png", dpi=200)
    plt.close(fig)

    dist = pd.DataFrame({
        "n": df["fllevel"].value_counts().sort_index(),
        "unweighted_pct": df["fllevel"].value_counts(normalize=True).sort_index() * 100,
        "weighted_pct": df.groupby("fllevel")["weight"].sum() / df["weight"].sum() * 100})
    dist.index = LEVELS
    dist.round(1).rename_axis("literacy_level").to_csv(TAB / "data_class_distribution.csv")
    ax = dist[["unweighted_pct", "weighted_pct"]].plot.bar(figsize=(7, 4), rot=15, color=["#8DA0CB", "#4C72B0"])
    ax.legend(["Sample (unweighted)", "Population (weighted)"])
    ax.set_ylabel("% of persons aged 10-64")
    ax.set_xlabel("")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "data_class_distribution.png", dpi=200)
    plt.close()

    miss = (df.isna().mean() * 100).round(1)
    miss = miss[miss > 0].sort_values(ascending=False)
    miss.rename("missing_pct").rename_axis("variable").to_csv(TAB / "data_missingness.csv")
    skills = [c for c in miss.index if c.startswith("dskill_") and c != "dskill_score"]
    top = miss.drop(skills)
    top["dskill_* (22 skill items)"] = miss[skills].mean()
    top = top.sort_values(ascending=False).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_xlabel("% missing")
    fig.tight_layout()
    fig.savefig(FIG / "data_missingness.png", dpi=200)
    plt.close(fig)

    parts = {name: df[df["split"] == name] for name in ["train", "val", "test"]}
    parts["province hold-out"] = df[df["prov_holdout"]]
    rows = []
    for name, d in parts.items():
        shares = d["fllevel"].value_counts(normalize=True).sort_index() * 100
        rows.append({"subset": name, "rows": len(d), "households": d["hhid"].nunique(),
                     **dict(zip(LEVELS, shares.round(1)))})
    split_tab = pd.DataFrame(rows).set_index("subset")
    split_tab.to_csv(TAB / "data_split_summary.csv")
    ax = split_tab[LEVELS][::-1].plot.barh(stacked=True, figsize=(8, 3.6))
    ax.set_xlabel("% of persons")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.legend(title="Literacy level", loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "data_split_balance.png", dpi=200)
    plt.close()


def report(df):
    w = df.groupby("fllevel")["weight"].sum()
    print(f"\nrows: {len(df):,}   columns: {df.shape[1]}")
    print("weighted literacy shares (expect ~3.8 / 3.1 / 22.3 / 70.8):",
          (100 * w / w.sum()).round(1).tolist())
    print("\nrows per split:\n", df["split"].value_counts().to_string())
    print("\nlevel shares per split:\n",
          pd.crosstab(df["split"], df["fllevel"], normalize="index").round(3).to_string())
    print(f"\nprovince hold-out rows: {df['prov_holdout'].sum():,}")
    miss = df.isna().sum()
    print("\ncolumns with missing values:\n", miss[miss > 0].sort_values(ascending=False).head(12).to_string())


if __name__ == "__main__":
    df = add_splits(clean(merge_files()))
    leaked = {c.lower() for c in LEAKAGE} & set(df.columns)
    assert not leaked, f"leakage columns present: {leaked}"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "analysis.parquet", index=False)
    report(df)
    save_outputs(df)
    print(f"\nsaved {OUT / 'analysis.parquet'}, tables to {TAB}, figures to {FIG}")