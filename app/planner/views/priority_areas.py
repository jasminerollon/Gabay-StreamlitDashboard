"""RQ1 - Priority Areas: survey-weighted rates and headcounts with 95% CIs and rank uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import load_csv, load_geojson
from ..core.geo import ATTRIBUTION, match_features
from ..core.ranking import rank_intervals, rank_label

NONE = "(none)"


def _guess(cols: list[str], keys: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    for k in keys:
        for c in cols:
            if k in c.lower() and c not in exclude:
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
            "half": pick(d, "CI half-width", _guess(cols, ["half", "moe", "ci_hw", "ci"],
                                                     exclude=tuple(x for x in cols if "low" in x.lower()
                                                                   or "upp" in x.lower()))),
        }
        e, f, g, h = st.columns(4)
        m["lo"] = pick(e, "CI lower (optional)", _guess(cols, ["lower", "ci_lo", "_lo"]))
        m["hi"] = pick(f, "CI upper (optional)", _guess(cols, ["upper", "ci_hi", "_hi"]))
        m["count"] = pick(g, "Headcount", _guess(cols, ["headcount", "count", "persons", "number"]))
        m["code"] = pick(h, "Area code (for map)", _guess(cols, ["psgc", "code", "_id", "prv", "reg_"]))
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
    return d.dropna(subset=["rate"]).reset_index(drop=True)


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
    note = f"Showing {len(m)} of {len(d)} {geo_level}s. Grey = no estimate. {ATTRIBUTION}"
    st.caption(note)
    if missing:
        with st.expander(f"{len(missing)} area(s) not on the map"):
            st.write(", ".join(missing))
            st.caption("Usually highly urbanized cities reported separately from their province, or a name the "
                       "boundary file spells differently. Mapping a PSGC code column fixes most cases.")


def render() -> None:
    ui.page_header("Priority Areas", "Where is support most needed? Survey-weighted share and number of people "
                   "below functional literacy, with 95% confidence intervals.", "RQ1 · Regional distribution",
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

    # Controls sit at the right of an "Overview" header row (Rank by is always far right).
    head, c1, c2 = st.columns([2.4, 1.1, 1.1], vertical_alignment="bottom")
    with head:
        ui.section("Overview", "below functional literacy, ages 10–64", icon="◫")
    levels = sorted(raw[m["level"]].dropna().unique().tolist()) if m["level"] != NONE else []
    levels = [lv for lv in levels if str(lv).lower() not in ("national", "country", "philippines")] or levels
    default_level = next((lv for lv in levels if "reg" in str(lv).lower()), levels[0] if levels else None)
    if levels and st.session_state.get("geo") not in levels:
        st.session_state["geo"] = default_level
    level = (c1.segmented_control("Geography", levels, key="geo",
                                  on_change=_keep_selection, args=("geo",))
             or default_level) if levels else "Area"
    st.session_state["_last_geo"] = level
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
    tab_chart, tab_map, tab_table = st.tabs([":material/bar_chart: Ranking", ":material/map: Map",
                                             ":material/table: Table"])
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
        st.caption("Whiskers are 95% CIs. " + (
            "**Navy**: CI entirely above the national rate · **blue**: CI includes it · **light blue**: entirely below. "
            if use_rate else "") + "Hover a bar, or open the Table tab, for its plausible rank range: "
            "areas whose CIs overlap cannot be reliably ordered.")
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

    ui.section("Shortlist", "compare areas side by side", icon="☰")
    pick = st.multiselect("Areas", d["area"].tolist(), placeholder="Choose areas to compare", label_visibility="collapsed")
    if pick:
        s = d[d["area"].isin(pick)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s["rate"], y=s["area"], mode="markers", marker=dict(size=13, color=C.PALETTE["accent"]),
                                 error_x=dict(type="data", symmetric=False, array=s["rate_hi"] - s["rate"],
                                              arrayminus=s["rate"] - s["rate_lo"], color=C.PALETTE["muted"]),
                                 name="Rate"))
        fig.update_layout(height=120 + 40 * len(s), xaxis_title="% below functional (95% CI)", showlegend=False)
        ui.chart(fig, key="shortlist")
