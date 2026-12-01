"""RQ2 - Risk Estimator: calibrated four-level probabilities, a risk tier and the top 3 reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import ArtifactError, load_bundle, load_schema
from ..core.schema import Feature, group_features
from ..core.scoring import explain, predict, tier

GROUP_ICONS = {"Core profile": ":material/person:", "Employment & 4Ps": ":material/work:",
               "Housing & utilities": ":material/home:", "Household assets": ":material/kitchen:",
               "Digital access": ":material/wifi:"}


def _widget(f: Feature):
    key = f"in_{f.name}"
    if f.is_categorical:
        opts = [C.UNKNOWN] + list(f.options.values())
        choice = st.selectbox(f.label, opts, key=key)
        inv = {v: k for k, v in f.options.items()}
        return np.nan if choice == C.UNKNOWN else inv[choice]
    if f.name.lower() == "age":
        return st.number_input(f.label, min_value=10, max_value=64, value=25, step=1, key=key)
    v = st.number_input(f.label, value=None, placeholder="blank = unknown", key=key)
    return np.nan if v is None else float(v)


def _prob_chart(p: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=p * 100, y=C.LEVELS, orientation="h",
        marker=dict(color=C.LEVEL_COLORS, line_width=0, cornerradius=8),
        text=[f"{v:.1%}" for v in p], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=260, xaxis=dict(range=[0, 108], ticksuffix="%", title=""),
                      yaxis=dict(autorange="reversed", title=""), bargap=0.35)
    return fig


def render() -> None:
    ui.page_header("Risk Estimator", "Score one profile to decide whether it should be flagged for a follow-up "
                   "literacy assessment.", "RQ2 · Profile screening", chip="Calibrated · isotonic")
    ui.callout(C.DISCLAIMER, "warn")
    try:
        bundle, feats = load_bundle(), load_schema()
    except (ArtifactError, Exception) as e:  # noqa: BLE001 - show any load failure to the user
        ui.empty_state("Model artifacts not available", str(e))
        return

    lo, hi = st.session_state.get("tier_cuts", C.DEFAULT_TIER_CUTS)
    groups = group_features(feats)
    vals: dict[str, object] = {}
    with st.form("risk_form", border=True):
        tabs = st.tabs([f"{GROUP_ICONS.get(g, '')} {g} ({len(fs)})" for g, fs in groups.items()])
        for tab, fs in zip(tabs, groups.values()):
            with tab:
                cols = st.columns(3)
                for i, f in enumerate(fs):
                    with cols[i % 3]:
                        vals[f.name] = _widget(f)
        st.caption("Leave anything you don't know as *Unknown*; the model treats it as missing, just as in training.")
        submitted = st.form_submit_button("Estimate risk", type="primary", icon=":material/insights:",
                                          use_container_width=True)
    if submitted:
        st.session_state["risk_result"] = vals
    vals = st.session_state.get("risk_result")
    if not vals:
        return

    names = [f.name for f in feats]
    row = pd.DataFrame([vals])[names]
    with st.spinner("Scoring..."):
        probs, risk = predict(bundle, row)
        exp = explain(bundle, row, feats)
    p0, r0 = probs[0], float(risk[0])
    tr = str(tier(np.array([r0]), lo, hi)[0])
    answered = int(row.notna().sum(axis=1).iloc[0])

    ui.section("Result", icon="◔")
    left, right = st.columns([1, 1.25], gap="large")
    with left, ui.card("risk_estimator_1"):
        st.markdown(f"**Risk of being below functional literacy** &nbsp; {ui.tier_badge(tr)}", unsafe_allow_html=True)
        ui.chart(ui.risk_gauge(r0, lo, hi, C.NATIONAL_BELOW_FUNCTIONAL), key="gauge")
        st.caption(f"Orange marker = national rate ({C.NATIONAL_BELOW_FUNCTIONAL:.1%}). "
                   f"Tiers: Moderate ≥ {lo:.0%}, High ≥ {hi:.0%}. {answered}/{len(names)} fields answered.")
    with right, ui.card("risk_estimator_2"):
        ui.card_title("Probability of each literacy level")
        ui.chart(_prob_chart(p0), key="probs")
        st.caption("Calibrated class probabilities. The four levels sum to 100%.")

    ui.section("Top 3 reasons", "what moves this estimate", icon="✦")
    if exp.table.empty:
        st.caption("No answered field changes the estimate.")
    for _, r in exp.table.iterrows():
        up = r["effect"] > 0
        color = C.PALETTE["bad"] if up else C.PALETTE["good"]
        mag = f"{abs(r['effect']):.1f} pts" if exp.unit == "pts" else f"{abs(r['effect']):.2f} {exp.unit}"
        st.markdown(
            f'<div class="bb-reason"><div class="left"><span class="badge" style="background:{color}">'
            f'{"!" if up else "✓"}</span><div><b>{r["label"]}</b><br><span>{r["value"]}</span></div></div>'
            f'<div style="color:{color};font-weight:700">{"▲ raises" if up else "▼ lowers"} risk · {mag}</div></div>',
            unsafe_allow_html=True)
    st.caption(f"Method: {exp.method}. Reasons describe the model, not causes; "
               "changing an answer is not a prediction of what an intervention would do.")
