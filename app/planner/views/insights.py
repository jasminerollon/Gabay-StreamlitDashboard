"""Insights (stretch): literacy by wealth quintile and digital-access tier. Associations only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import find_tables, load_csv

# Headline RQ3 results from the initial pipeline run (paper, RQ3 tables). Shown as context only.
RQ3_CORR = pd.DataFrame({
    "Adjustment": ["Unadjusted", "+ education, age, sex, urbanity", "+ wealth"],
    "Household access": [0.176, 0.084, 0.039],
    "Digital skills": [0.243, 0.112, 0.087],
})


def _correlation_chart() -> go.Figure:
    fig = go.Figure()
    for col, color in (("Household access", C.PALETTE["ink"]), ("Digital skills", C.PALETTE["accent"])):
        fig.add_trace(go.Bar(x=RQ3_CORR["Adjustment"], y=RQ3_CORR[col], name=col, marker_color=color,
                             marker=dict(cornerradius=10), marker_line_width=0, text=RQ3_CORR[col].map("{:.3f}".format), textposition="outside"))
    fig.update_layout(barmode="group", height=340, yaxis=dict(title="Weighted rank correlation", range=[0, 0.29]),
                      legend=dict(orientation="h", y=1.12), bargap=0.3)
    return fig


def _table_block(path: Path) -> None:
    d = load_csv(path)
    with ui.card(f"table_{path.stem}"):
        st.markdown(f"**{path.stem.replace('_', ' ').capitalize()}**")
        st.caption(f"`reports/tables/{path.name}`")
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            ui.table(d.round(3))
        with c2:
            ui.auto_bar(d, key=path.stem)


def render() -> None:
    ui.page_header("Insights", "How literacy varies with household wealth and digital access.",
                   "RQ2 / RQ3 · Context for planners", chip="Associations, not causes")
    ui.callout("These are survey associations. Digital access largely tracks material resources: the correlation "
               "with literacy shrinks from <b>.176</b> to <b>.039</b> once education, demographics, urbanity and "
               "wealth are controlled. Do not read them as effects of providing devices or connectivity.", "info")

    ui.kpi_row([
        ui.kpi("Digital index · illiterate", "1.72 / 8", "27.2% have none ·", delta="-1.16 vs functional", trend="up", spark=[2.88, 2.32, 2.07, 1.72], help="Survey-weighted mean, 0-8"),
        ui.kpi("Digital index · functional", "2.88 / 8", "6.0% have none ·", delta="+1.16 vs illiterate", trend="down", spark=[1.72, 2.07, 2.32, 2.88], help="Survey-weighted mean, 0-8"),
        ui.kpi("Internet use", "37% → 82%", "illiterate → functional", spark=[37.3, 82.4], help="Used the internet in the past three months"),
        ui.kpi("Correlation after controls", ".039", "household access ·", delta="from .176", trend="down", spark=[.176, .084, .039], help="Weighted partial rank correlation with literacy; skills: .243 → .087"),
    ])

    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1, ui.card("insights_2"):
        ui.card_title("Correlation with literacy level shrinks after adjustment")
        ui.chart(_correlation_chart(), key="rq3corr")
    with c2, ui.card("insights_3"):
        ui.card_title("Reading the result")
        st.markdown("""
- Households with more digital resources tend to have higher literacy, but much of that overlaps with
  education and wealth.
- **Individual digital skills** keep a larger adjusted association than household access.
- Low skill scores can reflect **lack of opportunity** (non-users scored 0), not only lack of skill.
- For planning, digital access works as a **marker of material disadvantage**, not as a lever.
""")

    wealth = find_tables("wealth_quintile_*.csv", "*wealth*.csv")
    digital = find_tables("rq3_*.csv", "*digital*.csv")
    tabs = st.tabs([":material/payments: Wealth quintile", ":material/wifi: Digital access", ":material/image: Figures"])
    with tabs[0]:
        if not wealth:
            ui.empty_state("No wealth tables", "Expected <code>reports/tables/wealth_quintile_*.csv</code> (notebook 03).")
        for p in wealth:
            _table_block(p)
    with tabs[1]:
        if not digital:
            ui.empty_state("No RQ3 tables", "Expected <code>reports/tables/rq3_*.csv</code> (notebook 06).")
        for p in [p for p in digital if p not in wealth]:
            _table_block(p)
    with tabs[2]:
        imgs = sorted(set(C.FIGURES.glob("rq3_*.png")) | set(C.FIGURES.glob("wealth*.png")))
        if not imgs:
            ui.empty_state("No figures", "Expected <code>reports/figures/rq3_*.png</code> or <code>wealth*.png</code>.")
        cols = st.columns(2)
        for i, p in enumerate(imgs):
            cols[i % 2].image(str(p), caption=p.name, use_container_width=True)
