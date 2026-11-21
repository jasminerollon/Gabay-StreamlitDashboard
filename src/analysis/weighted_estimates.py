import numpy as np
import pandas as pd

REGIONS = {13: "NCR", 14: "CAR", 1: "I - Ilocos", 2: "II - Cagayan Valley",
           3: "III - Central Luzon", 4: "IV-A - CALABARZON", 17: "MIMAROPA", 5: "V - Bicol",
           6: "VI - Western Visayas", 7: "VII - Central Visayas", 8: "VIII - Eastern Visayas",
           9: "IX - Zamboanga Peninsula", 10: "X - Northern Mindanao", 11: "XI - Davao",
           12: "XII - SOCCSKSARGEN", 16: "XIII - Caraga", 19: "BARMM"}

OUTCOMES = ["lvl0", "lvl1", "lvl2", "lvl3", "below_functional"]


def add_indicators(df):
    df = df.copy()
    for k in range(4):
        df[f"lvl{k}"] = (df["fllevel"] == k).astype(int)
    return df


def cluster_id(df):
    # PSU numbers repeat across provinces, so a cluster = province + PSU number
    return (df["prv"].astype(int).astype(str) + "-" + df["psu"].astype(int).astype(str)).to_numpy()


def weighted_share(d, z):
    """Weighted share of a 0/1 indicator and its 95% CI half-width (PSU-clustered)."""
    w = d["weight"].to_numpy()
    p = np.average(z, weights=w)
    a = pd.Series(w * (z - p)).groupby(cluster_id(d)).sum()
    k = len(a)
    se = np.sqrt(k / (k - 1) * (a ** 2).sum()) / w.sum()
    return p, 1.96 * se


def estimate(df, by, outcomes=OUTCOMES):
    """One row per group: sample size, population, and % / CI / headcount per outcome."""
    rows = []
    for key, d in df.groupby(by):
        pop = d["weight"].sum()
        row = {by: key, "n": len(d), "population": pop}
        for o in outcomes:
            p, hw = weighted_share(d, d[o].to_numpy())
            row[o + "_pct"], row[o + "_ci"], row[o + "_count"] = 100 * p, 100 * hw, p * pop
        rows.append(row)
    return pd.DataFrame(rows)


def regional_profile(df):
    t = estimate(add_indicators(df), "reg")
    t.insert(1, "region", t["reg"].map(REGIONS))
    t["rank_rate"] = t["below_functional_pct"].rank(ascending=False).astype(int)
    t["rank_headcount"] = t["below_functional_count"].rank(ascending=False).astype(int)
    return t.sort_values("rank_rate")