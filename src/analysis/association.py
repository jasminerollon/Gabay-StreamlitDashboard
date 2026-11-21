import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.analysis.weighted_estimates import cluster_id


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def _resid(y, X, w):
    X = sm.add_constant(X)
    return y - sm.WLS(y, X, weights=w).fit().predict(X)


def controls(df, names):
    parts = []
    if "educ" in names:
        parts.append(pd.get_dummies(df["educ"], prefix="educ", drop_first=True, dtype=float))
    if "age" in names:
        parts.append(df[["age"]].astype(float))
    if "sex" in names:
        parts.append((df["sex"] == 2).astype(float).rename("female"))
    if "urbanity" in names:
        parts.append((df["urbanity"] == 2).astype(float).rename("rural"))
    if "wealth" in names:
        parts.append(df[["wealth"]])
    return pd.concat(parts, axis=1)


def correlations(df, x, control_sets):
    """Weighted Spearman between literacy level and x; partial versions for each control set."""
    w = df["weight"].to_numpy()
    rx, ry = df[x].rank().to_numpy(), df["fllevel"].rank().to_numpy()
    out = {"unadjusted": wcorr(rx, ry, w)}
    for label, names in control_sets.items():
        C = controls(df, names).to_numpy()
        out[label] = wcorr(_resid(rx, C, w), _resid(ry, C, w), w)
    return out


def correlations_ci(df, x, control_sets, reps=100, seed=0):
    """Point estimates plus 95% CIs from a bootstrap that resamples PSU clusters."""
    est = correlations(df, x, control_sets)
    groups = pd.Series(np.arange(len(df))).groupby(cluster_id(df)).apply(np.array).to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        idx = np.concatenate(groups[rng.integers(0, len(groups), len(groups))])
        draws.append(correlations(df.iloc[idx], x, control_sets))
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"corr": pd.Series(est), "ci_low": draws.quantile(0.025),
                         "ci_high": draws.quantile(0.975)})


def ordinal_models(df, x, control_sets, sample=None, seed=0):
    """Proportional-odds logistic regression of literacy level on x (odds ratio per 1 SD of x).
    Unweighted (statsmodels cannot weight this model); SEs are clustered by PSU."""
    d = df.sample(sample, random_state=seed) if sample else df
    z = ((d[x] - d[x].mean()) / d[x].std()).rename(x)
    rows = []
    for label, names in ({"unadjusted": []} | control_sets).items():
        X = pd.concat([z, controls(d, names)], axis=1) if names else z.to_frame()
        res = OrderedModel(d["fllevel"].astype(int), X, distr="logit").fit(
            method="bfgs", disp=False, maxiter=500,
            cov_type="cluster", cov_kwds={"groups": pd.factorize(cluster_id(d))[0]})
        b, se = res.params[x], res.bse[x]
        rows.append({"model": label, "odds_ratio": np.exp(b),
                     "ci_low": np.exp(b - 1.96 * se), "ci_high": np.exp(b + 1.96 * se)})
    return pd.DataFrame(rows)