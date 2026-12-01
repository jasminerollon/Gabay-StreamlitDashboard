"""RQ1 - Priority Areas: survey-weighted rates and headcounts with 95% CIs and rank uncertainty."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import load_csv, load_geojson
from ..core.compare import pairwise, quadrant, rate_difference
from ..core.geo import match_features
from ..core.ranking import rank_intervals, rank_label

NONE = "(none)"


def _guess(cols: list[str], keys: list[str], skip: tuple[str, ...] = ("rank",)) -> str | None:
    """First column matching a key, trying keys in order.

    Short keys (<= 3 letters, e.g. 'ci', 'reg') must equal a whole name part ('below_functional_ci'),
    longer ones may appear anywhere. Columns with a part in `skip` (default: rank columns) are ignored.
    """
    def parts(c: str) -> set[str]:
        return set(re.split(r"[^a-z0-9]+", c.lower()))

    usable = [c for c in cols if not parts(c) & set(skip)]
    for k in keys:
        for c in usable:
            if k in parts(c) or (len(k) > 3 and k in c.lower()):
                return c
    return None


def _column_mapping(df: pd.DataFrame) -> dict[str, str]:
    cols = list(df.columns)
    opts = [NONE] + cols

    def pick(col, label, guess):
        return col.selectbox(label, opts, index=opts.index(guess) if guess in opts else 0, key=f"map_{label}")

    with st.expander("Data source · column mapping (auto-detected)", icon=":material/tune:"):
        st.caption(f"Reading `{C.AREA_PATH.relative_to(C.ROOT)}`. Change a mapping only if detection is wrong.")
        a, b, c, d = st.columns(4)
        m = {
            "level": pick(a, "Geography level", _guess(cols, ["level", "geo", "type"])),
            "name": pick(b, "Area name", _guess(cols, ["area", "region", "province", "name"])),
            "rate": pick(c, "Below-functional rate", _guess(cols, ["below", "rate", "pct", "percent", "share"])),
            "half": pick(d, "CI half-width", _guess(cols, ["half", "moe", "margin", "ci_hw", "ci"],
                                                     skip=("rank", "lower", "upper", "lo", "hi", "low", "upp"))),
        }
        e, f, g, h = st.columns(4)
        m["lo"] = pick(e, "CI lower (optional)", _guess(cols, ["lower", "ci_lo", "lo", "low"]))
        m["hi"] = pick(f, "CI upper (optional)", _guess(cols, ["upper", "ci_hi", "hi", "upp", "high"]))
        m["count"] = pick(g, "Headcount", _guess(cols, ["headcount", "count", "persons", "number"]))
        m["code"] = pick(h, "Area code (for map)", _guess(cols, ["psgc", "code", "reg", "prv", "id"]))
    return m


def _keep_selection(key: str) -> None:
    """segmented_control clears itself when the active option is clicked again; undo that."""
    if st.session_state.get(key) is None:
        st.session_state[key] = st.session_state.get(f"_last_{key}")


def _num(col: pd.Series) -> pd.Series:
    return pd.to_numeric(col, errors="coerce")


def _prepare(df: pd.DataFrame, m: dict[str, str]) -> pd.DataFrame:
    """Normalize units column by column: rates/CIs to percentage points, headcount to persons."""
    d = pd.DataFrame({"area": df[m["name"]].astype(str).values})
    rate = _num(df[m["rate"]]).values
    rate_is_prop = np.nanmax(rate) <= 1.0
    d["rate"] = rate * 100 if rate_is_prop else rate
    if m["lo"] != NONE and m["hi"] != NONE:
        lo, hi = _num(df[m["lo"]]).values, _num(df[m["hi"]]).values
        k = 100 if np.nanmax(hi) <= 1.0 else 1          # CI bounds stored as proportions
        d["rate_lo"], d["rate_hi"] = lo * k, hi * k
    elif m["half"] != NONE:
        hw = _num(df[m["half"]]).values
        k = 100 if (rate_is_prop or np.nanmax(hw) <= 0.3) else 1   # < 0.3 pts is implausible for an area CI
        d["rate_lo"], d["rate_hi"] = d["rate"] - hw * k, d["rate"] + hw * k
    else:
        d["rate_lo"] = d["rate_hi"] = d["rate"]
    if m["count"] != NONE:
        hc = _num(df[m["count"]]).values
        d["headcount"] = hc * 1e6 if np.nanmax(hc) < 100 else hc   # stored in millions
    else:
        d["headcount"] = np.nan
    # Headcount CI: N_below = rate * population, so its CI scales with the rate CI.
    pop = d["headcount"] / d["rate"].replace(0, np.nan)
    d["count_lo"], d["count_hi"] = d["rate_lo"] * pop, d["rate_hi"] * pop
    d["code"] = df[m["code"]].values if m["code"] != NONE else d["area"].values
    for k, col in _level_columns(df).items():          # lvl0_pct ... lvl3_pct (optional)
        x = _num(df[col]).values
        d[f"lvl{k}"] = x * 100 if np.nanmax(x) <= 1.0 else x
    return d.dropna(subset=["rate"]).reset_index(drop=True)


def _level_columns(df: pd.DataFrame) -> dict[int, str]:
    """Find the four literacy-level share columns, e.g. lvl0_pct, level_1, fllevel2_share."""
    found = {}
    for c in df.columns:
        mt = re.fullmatch(r"(?:fl)?(?:lvl|level)_?([0-3])(?:_?(?:pct|percent|share|prop))?", c.lower())
        if mt:
            found.setdefault(int(mt.group(1)), c)
    return found if len(found) == 4 else {}


def _code_label(name: str) -> str:
    """'IX - Zamboanga Peninsula' -> 'IX'; names without a code ('BARMM', 'NCR') stay as they are."""
    return name.split(" - ", 1)[0] if " - " in name else name


def _short(name: str) -> str:
    """'IX - Zamboanga Peninsula' -> 'Zamboanga Peninsula' (for chart labels)."""
    return name.split(" - ", 1)[1] if " - " in name else name


def _geo_level(level: str, d: pd.DataFrame) -> tuple[str, dict | None, pd.Series]:
    """Pick region/province boundaries from the Geography choice, or by best match if unknown."""
    lv = level.lower()
    order = ["province"] if "prov" in lv else ["region"] if "reg" in lv else ["region", "province"]
    best = ("region", None, pd.Series(dtype=float))
    for name in order:
        gj = load_geojson(name)
        if gj is None:
            continue
        ids = match_features(d["area"], d["code"], gj, name)
        if best[1] is None or ids.notna().sum() > best[2].notna().sum():
            best = (name, gj, ids)
    return best


def _map(d: pd.DataFrame, level: str, value: str, label: str, use_rate: bool) -> None:
    geo_level, gj, ids = _geo_level(level, d)
    if gj is None:
        ui.callout("No boundary file found. Run <code>python scripts/build_ph_boundaries.py</code> to create "
                   "<code>app/assets/geo/ph_regions.geojson</code> and <code>ph_provinces.geojson</code>.", "info")
        return
    m = d.assign(_id=ids).dropna(subset=["_id"])
    if m.empty:
        ui.callout("None of the area names or codes matched the boundary file. Map an <b>Area code</b> "
                   "column (PSGC region/province code) in the column mapping above.", "warn")
        return
    for f in gj["features"]:
        f["id"] = f["properties"]["psgc"]
    all_ids = [f["id"] for f in gj["features"]]
    fmt = ".1f" if use_rate else ",.0f"
    unit = "%" if use_rate else ""
    fig = go.Figure()
    # MapLibre map with a blank style: no internet tiles needed (works offline at the defense)
    fig.add_trace(go.Choroplethmap(    # base layer: every boundary, so unmatched areas still show
        geojson=gj, locations=all_ids, z=[0] * len(all_ids), showscale=False, hoverinfo="skip",
        colorscale=[[0, "#E4E4EA"], [1, "#E4E4EA"]], marker_line_color="#FFFFFF", marker_line_width=0.6))
    fig.add_trace(go.Choroplethmap(
        geojson=gj, locations=m["_id"], z=m[value], colorscale=C.BLUES[::-1],
        marker_line_color="#FFFFFF", marker_line_width=0.8,
        colorbar=dict(title=dict(text="% below<br>functional" if use_rate else "Persons", side="top"),
                      thickness=12, len=0.6, ticksuffix=unit, outlinewidth=0),
        customdata=np.stack([m["area"], m["rate"], m["rate_lo"], m["rate_hi"],
                             [rank_label(b, w) for b, w in zip(m["best"], m["worst"])],
                             m["headcount"].fillna(-1)], -1),
        hovertemplate=("<b>%{customdata[0]}</b><br>Below functional: %{customdata[1]:.1f}% "
                       "(95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f})"
                       "<br>Persons: %{customdata[5]:,.0f}<br>Plausible rank: %{customdata[4]}<extra></extra>")))
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=0, b=0),
                      map=dict(style="white-bg", center=dict(lat=12.3, lon=122.3), zoom=4.55))

    left, right = st.columns([2.2, 1], gap="large")
    with left, ui.card("priority_map"):
        ui.chart(fig, key="map")
    with right, ui.card("priority_map_top"):
        ui.card_title(f"Top 10 {geo_level}s by {'rate' if use_rate else 'headcount'}")
        top = m.nsmallest(10, "rank")[["rank", "area", value]].rename(
            columns={"rank": "Rank", "area": "Area", value: "Rate %" if use_rate else "Persons"})
        ui.table(top.round(1), column_config={"Rate %": st.column_config.ProgressColumn(
            "Rate %", min_value=0, max_value=float(max(50, m["rate"].max())), format="%.1f"),
            "Persons": st.column_config.NumberColumn("Persons", format="localized")})
    missing = d.loc[ids.isna(), "area"].tolist()
    if missing:
        with st.expander(f"{len(missing)} area(s) not on the map"):
            st.write(", ".join(missing))
            st.caption("Usually highly urbanized cities reported separately from their province, or a name the "
                       "boundary file spells differently. Mapping a PSGC code column fixes most cases.")


def _levels_tab(d: pd.DataFrame, key: str, below_only_default: bool = False) -> None:
    """RQ1: share of each of the four literacy levels per area (stacked bars)."""
    if "lvl0" not in d:
        ui.callout("Add the four level shares (<code>lvl0_pct</code> … <code>lvl3_pct</code>) to "
                   "<code>area_estimates.csv</code> to see this breakdown.", "info")
        return
    below_only = st.toggle("Show only the three levels below functional", value=below_only_default,
                           key=f"below_only_{key}")
    ks = [0, 1, 2] if below_only else [0, 1, 2, 3]
    fig = go.Figure()
    for k in ks:
        fig.add_trace(go.Bar(
            y=d["area"], x=d[f"lvl{k}"], orientation="h", name=C.LEVELS[k],
            marker=dict(color=C.LEVEL_COLORS[k], line_width=0),
            text=[f"{x:.1f}" for x in d[f"lvl{k}"]], textposition="inside", textangle=0,
            insidetextanchor="middle", textfont=dict(color="#fff" if k < 2 else C.PALETTE["ink"], size=11),
            hovertemplate="<b>%{y}</b><br>" + C.LEVELS[k] + ": %{x:.1f}%<extra></extra>"))
    compact = len(d) <= 6        # Compare section: fewer, thinner bars and the legend underneath
    fig.update_layout(barmode="stack", height=(110 + 60 * len(d)) if compact else max(420, 30 * len(d)),
                      bargap=0.45 if compact else 0.3,
                      uniformtext=dict(minsize=9, mode="hide"),      # hide labels that don't fit
                      yaxis=dict(autorange="reversed", title="", showgrid=False),
                      margin=dict(l=10, r=10, t=10, b=90 if compact else 10),
                      xaxis=dict(title="" if compact else "% of persons aged 10–64", ticksuffix="%",
                                 range=[0, 100] if not below_only else None),
                      legend=dict(orientation="h", x=0, traceorder="normal",
                                  **({"y": -0.12, "yanchor": "top"} if compact else {"y": 1.06})))
    with ui.card(f"levels_{key}"):
        ui.chart(fig, key=f"levels_chart_{key}")


def _label_positions(x: np.ndarray, y: np.ndarray, dx: float, dy: float) -> list[str]:
    """Simple de-cluttering: neighbours closer than (dx, dy) get alternating label positions."""
    slots = ["top center", "bottom center", "middle right", "middle left"]
    pos: list[str] = [""] * len(x)
    for i in np.argsort(x):
        taken = {pos[j] for j in range(len(x)) if pos[j] and abs(x[j] - x[i]) < dx and abs(y[j] - y[i]) < dy}
        pos[i] = next((s for s in slots if s not in taken), "top center")
    return pos


def _quadrant_tab(d: pd.DataFrame) -> None:
    """Rate vs headcount: separates high-prevalence areas from areas with many affected people."""
    nat = C.NATIONAL_BELOW_FUNCTIONAL * 100
    cut = float(d["headcount"].median())
    q = [quadrant(r, h, nat, cut) for r, h in zip(d["rate"], d["headcount"])]
    colors = {"High rate · many people": C.BLUES[0], "High rate · fewer people": C.BLUES[2],
              "Lower rate · many people": C.BLUES[3], "Lower rate · fewer people": "#B8B8C4"}
    y, ylo, yhi = d["headcount"] / 1e6, d["count_lo"] / 1e6, d["count_hi"] / 1e6
    fig = go.Figure(go.Scatter(
        x=d["rate"], y=y, mode="markers+text", text=[_code_label(a) for a in d["area"]],
        textposition=_label_positions(d["rate"].to_numpy(), y.to_numpy(), dx=1.6,
                                      dy=0.1 * float(y.max())),
        textfont=dict(size=11, color=C.PALETTE["text"]),
        marker=dict(size=14, color=[colors[x] for x in q], line=dict(color="#fff", width=1.5)),
        error_x=dict(type="data", symmetric=False, array=d["rate_hi"] - d["rate"],
                     arrayminus=d["rate"] - d["rate_lo"], color="rgba(17,17,20,.35)", thickness=1, width=0),
        error_y=dict(type="data", symmetric=False, array=yhi - y, arrayminus=y - ylo,
                     color="rgba(17,17,20,.35)", thickness=1, width=0),
        customdata=np.stack([d["area"], q, d["rate_lo"], d["rate_hi"]], -1),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Rate %{x:.1f}% "
                      "(95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f})<br>%{y:.2f} M persons<extra></extra>"))
    fig.add_vline(x=nat, line_dash="dash", line_color=C.PALETTE["ink"], line_width=1)
    fig.add_hline(y=cut / 1e6, line_dash="dash", line_color=C.PALETTE["ink"], line_width=1)
    x0, x1 = float(d["rate_lo"].min()) - 1, float(d["rate_hi"].max()) + 1
    y1 = float(yhi.max()) * 1.12
    for text, x, yy, anchor in (("HIGH RATE · MANY PEOPLE", x1, y1, "right"), ("LOWER RATE · MANY PEOPLE", x0, y1, "left"),
                                ("HIGH RATE · FEWER PEOPLE", x1, 0, "right"), ("LOWER RATE · FEWER PEOPLE", x0, 0, "left")):
        fig.add_annotation(x=x, y=yy, text=text, showarrow=False, xanchor=anchor, yanchor="top" if yy else "bottom",
                           font=dict(size=10, color=C.PALETTE["muted"]))
    fig.update_layout(height=560, showlegend=False, xaxis=dict(title="% below functional literacy", range=[x0, x1],
                      ticksuffix="%"), yaxis=dict(title="Persons below functional (millions)", range=[0, y1]))
    with ui.card("quadrant"):
        ui.chart(fig, key="quadrant_chart")


def _compare_section(d: pd.DataFrame, has_count: bool) -> None:
    ui.section("Compare", "is the difference between areas real?", icon="⇄")
    pick = st.multiselect("Areas to compare", d["area"].tolist(), max_selections=6, key="cmp",
                          placeholder="Choose 2 or more areas to compare", label_visibility="collapsed")
    if len(pick) < 2:
        return
    s = d.set_index("area").loc[pick].reset_index()

    if len(pick) == 2:
        a, b = s.iloc[0], s.iloc[1]
        r = rate_difference(a["area"], a["rate"], (a["rate_hi"] - a["rate_lo"]) / 2,
                            b["area"], b["rate"], (b["rate_hi"] - b["rate_lo"]) / 2)
        ui.kpi_row([
            ui.kpi(_short(a["area"]), f"{a['rate']:.1f}%", f"95% CI {a['rate_lo']:.1f}–{a['rate_hi']:.1f}"
                   + (f" · {a['headcount'] / 1e6:.2f} M persons" if has_count else "")),
            ui.kpi(_short(b["area"]), f"{b['rate']:.1f}%", f"95% CI {b['rate_lo']:.1f}–{b['rate_hi']:.1f}"
                   + (f" · {b['headcount'] / 1e6:.2f} M persons" if has_count else "")),
            ui.kpi("Difference", f"{r.diff:+.1f} pts", f"95% CI {r.lo:+.1f} to {r.hi:+.1f} ·",
                   delta="different" if r.significant else "not distinguishable",
                   trend="up" if r.significant else "flat",
                   help="Rate of the first area minus the second, with the 95% CI of the difference"),
        ])
        ui.callout(f"<b>{r.verdict}.</b> " + (
            f"{_short(r.a if r.diff > 0 else r.b)}'s below-functional rate is higher by "
            f"{abs(r.diff):.1f} points, and the 95% CI of the difference excludes zero."
            if r.significant else
            "The 95% CI of the difference includes zero, so the survey cannot tell these two areas apart; "
            "treat them as equal priority on rate."), "ok" if r.significant else "info")
    else:
        pw = pairwise(s)
        n_sig = int(pw["_significant"].sum())
        ui.card_title(f"{n_sig} of {len(pw)} pairs are statistically different")
        ui.table(pw.drop(columns="_significant"))

    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1, ui.card("cmp_rates"):
        ui.card_title("Below-functional rate (95% CI)")
        fig = go.Figure(go.Scatter(
            x=s["rate"], y=s["area"], mode="markers", marker=dict(size=14, color=C.PALETTE["accent"]),
            error_x=dict(type="data", symmetric=False, array=s["rate_hi"] - s["rate"],
                         arrayminus=s["rate"] - s["rate_lo"], color=C.PALETTE["ink"], thickness=1.3, width=6),
            hovertemplate="<b>%{y}</b><br>%{x:.1f}%<extra></extra>"))
        fig.add_vline(x=C.NATIONAL_BELOW_FUNCTIONAL * 100, line_dash="dash", line_color=C.PALETTE["muted"])
        fig.update_layout(height=110 + 55 * len(s), yaxis=dict(autorange="reversed", title="", showgrid=False),
                          xaxis=dict(title="", ticksuffix="%"), showlegend=False)
        ui.chart(fig, key="cmp_chart")
    with c2:
        _levels_tab(s, key="cmp", below_only_default=True)

    out = pd.DataFrame({"Area": s["area"], "Rate %": s["rate"].round(2),
                        "CI low": s["rate_lo"].round(2), "CI high": s["rate_hi"].round(2),
                        "Plausible rank": [rank_label(b, w) for b, w in zip(s["best"], s["worst"])]})
    if has_count:
        out["Persons below functional"] = s["headcount"].round(0)
    for k in range(4):
        if f"lvl{k}" in s:
            out[f"{C.LEVELS[k]} %"] = s[f"lvl{k}"].round(2)
    st.download_button("Download comparison (CSV)", out.to_csv(index=False), "area_comparison.csv",
                       icon=":material/download:")


def render() -> None:
    ui.page_header("Priority Areas", "RQ1 · Regional distribution",
                   chip="Ages 10–64 · weighted")
    if not C.AREA_PATH.exists():
        ui.empty_state("No area estimates yet", "Run <code>python -m src.export.export_app_artifacts</code> to "
                       "write <code>app/artifacts/area_estimates.csv</code>.")
        return
    raw = load_csv(C.AREA_PATH)
    m = _column_mapping(raw)
    if NONE in (m["name"], m["rate"]):
        ui.callout("Map the <b>area name</b> and <b>rate</b> columns above to continue.", "warn")
        ui.table(raw)
        return

    # Header row: title on the left, "Rank by" on the right. The page shows regions (RQ1's
    # reporting level); province rows in area_estimates.csv are not shown.
    head, c2 = st.columns([3.5, 1.1], vertical_alignment="bottom")
    with head:
        ui.section("Overview", "below functional literacy by region, ages 10–64", icon="◫")
    levels = sorted(raw[m["level"]].dropna().unique().tolist()) if m["level"] != NONE else []
    level = next((lv for lv in levels if "reg" in str(lv).lower()), None) if levels else "Area"
    if level is None:   # level column exists but has no region rows: use everything
        levels, level = [], "Area"
    has_count = m["count"] != NONE
    metric_opts = ["Rate", "Headcount"] if has_count else ["Rate"]
    if st.session_state.get("metric") not in metric_opts:
        st.session_state["metric"] = "Rate"
    metric = c2.segmented_control("Rank by", metric_opts, key="metric", on_change=_keep_selection,
                                  args=("metric",)) or "Rate"
    st.session_state["_last_metric"] = metric
    sub = raw[raw[m["level"]] == level] if levels and level is not None else raw
    d = _prepare(sub, m)
    if d.empty:
        ui.empty_state("No rows for this selection", "Check the column mapping.")
        return

    use_rate = metric == "Rate"
    v, lo, hi = ("rate", "rate_lo", "rate_hi") if use_rate else ("headcount", "count_lo", "count_hi")
    d = d.sort_values(v, ascending=False).reset_index(drop=True)
    r = rank_intervals(d[v].values, d[lo].values, d[hi].values)
    d = pd.concat([d, r], axis=1)
    d["rate_rank"] = d["rate"].rank(ascending=False, method="min").astype(int)
    if has_count:
        d["count_rank"] = d["headcount"].rank(ascending=False, method="min").astype(int)

    # ---- KPIs
    half = (d["rate_hi"] - d["rate_lo"]) / 2
    pop = (d["headcount"] / (d["rate"] / 100)).sum() if has_count else np.nan
    overall = d["headcount"].sum() / pop * 100 if has_count and pop else np.nan
    separable = int((d["overlaps"] == 0).sum())
    top = d.iloc[0]
    nat = C.NATIONAL_BELOW_FUNCTIONAL * 100
    gap = top["rate"] - nat
    ui.kpi_row([
        ui.kpi("Highest " + ("rate" if use_rate else "headcount"),
               f"<span style='font-size:1.3rem'>{top['area']}</span>",
               f"{top['rate']:.1f}% · vs national" if use_rate else f"{top['headcount'] / 1e6:.2f} M · {top['rate']:.1f}% vs national",
               delta=f"{gap:+.1f} pts", trend="up" if gap > 0 else "down",
               help="Area ranked first by the selected metric"),
        ui.kpi("Persons below functional", f"{d['headcount'].sum() / 1e6:.1f} M" if has_count else "—",
               f"{overall:.1f}% of selected areas" if has_count else "Headcount column not mapped",
               spark=d.sort_values("headcount")["headcount"].tail(10).values if has_count else None,
               help="Sum of survey-weighted headcounts"),
        ui.kpi("Median CI half-width", f"±{half.median():.1f} pts",
               f"range ±{half.min():.1f} to ±{half.max():.1f}",
               spark=np.sort(half.values)[:: max(1, len(half) // 10)],
               help="Half the width of the 95% confidence interval"),
        ui.kpi("Above national rate", f"{int((d['rate_lo'] > nat).sum())} / {len(d)}",
               f"CI entirely above {nat:.1f}% · {separable} fully separable",
               spark=d["rate"].values[::-1][:: max(1, len(d) // 10)],
               help="Areas whose whole 95% CI lies above the national below-functional rate"),
    ])

    if not use_rate:
        ui.callout("Headcount CIs are scaled from the rate CI (population treated as fixed). "
                   "High-headcount areas can have low rates; read both rankings together.", "info")
    if half.median() >= 3:
        ui.callout(f"Intervals are wide here (median ±{half.median():.1f} points). Many areas cannot be told apart; "
                   "use the <b>plausible rank range</b>, not the single rank, when shortlisting.", "warn")

    ui.section("Ranking", "95% confidence intervals", icon="▥")
    tab_chart, tab_levels, tab_quad, tab_map, tab_table = st.tabs([
        ":material/bar_chart: Ranking", ":material/stacked_bar_chart: Four levels",
        ":material/scatter_plot: Rate vs headcount", ":material/map: Map", ":material/table: Table"])
    xlab = "% below functional literacy" if use_rate else "Persons below functional literacy"
    with tab_chart:
        if use_rate:   # compare each CI with the national rate
            nat = C.NATIONAL_BELOW_FUNCTIONAL * 100
            colors = [C.BLUES[0] if l > nat else C.BLUES[3] if h < nat else C.BLUES[2]
                      for l, h in zip(d["rate_lo"], d["rate_hi"])]
        else:
            colors = [C.PALETTE["accent"]] * len(d)
        fig = go.Figure(go.Bar(
            x=d[v], y=d["area"], orientation="h", marker=dict(color=colors, line_width=0, cornerradius=8),
            error_x=dict(type="data", symmetric=False, array=(d[hi] - d[v]).values,
                         arrayminus=(d[v] - d[lo]).values, color=C.PALETTE["ink"], thickness=1.3, width=4),
            customdata=np.stack([d[lo], d[hi], [rank_label(b, w) for b, w in zip(d["best"], d["worst"])]], -1),
            hovertemplate="<b>%{y}</b><br>%{x:,.1f}  (95% CI %{customdata[0]:,.1f}–%{customdata[1]:,.1f})"
                          "<br>Plausible rank %{customdata[2]}<extra></extra>"))
        if use_rate:
            fig.add_vline(x=C.NATIONAL_BELOW_FUNCTIONAL * 100, line_dash="dash", line_color=C.PALETTE["ink"],
                          annotation_text=f"National {C.NATIONAL_BELOW_FUNCTIONAL:.1%}",
                          annotation_font_color=C.PALETTE["muted"])
        fig.update_layout(height=max(420, 28 * len(d)), yaxis=dict(autorange="reversed", title="", showgrid=False),
                          xaxis_title=xlab, bargap=0.3)
        with ui.card("priority_areas_1"):
            ui.chart(fig, key="rank_chart")
    with tab_levels:
        _levels_tab(d, key="all")
    with tab_quad:
        if has_count:
            _quadrant_tab(d)
        else:
            ui.callout("Map a <b>Headcount</b> column to compare rate with the number of people affected.", "info")
    with tab_map:
        _map(d, str(level), v, xlab, use_rate)
    with tab_table:
        out = pd.DataFrame({
            "Rank": d["rank"], "Area": d["area"],
            "Rate %": d["rate"].round(1), "Rate CI": [f"{a:.1f}–{b:.1f}" for a, b in zip(d["rate_lo"], d["rate_hi"])],
        })
        if has_count:
            out["Persons"] = d["headcount"].round(0)
            out["Rank by rate"], out["Rank by headcount"] = d["rate_rank"], d["count_rank"]
        out["Plausible rank"] = [rank_label(b, w) for b, w in zip(d["best"], d["worst"])]
        out["Tied with"] = [f"{o} area(s)" if o else "separable" for o in d["overlaps"]]
        ui.table(out, column_config={
            "Rate %": st.column_config.ProgressColumn("Rate %", min_value=0, max_value=100, format="%.1f"),
            "Persons": st.column_config.NumberColumn("Persons", format="localized"),
        })
        st.download_button("Download ranking (CSV)", out.to_csv(index=False), f"priority_{level}_{metric}.csv",
                           icon=":material/download:")

    _compare_section(d, has_count)
