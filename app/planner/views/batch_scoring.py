"""Batch Scoring: score an uploaded CSV, summarize by area and, if FLLEVEL is present, evaluate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import load_bundle, load_csv, load_schema
from ..core.schema import Feature, coerce_code, validate_frame
from ..core.scoring import predict, predicted_level, tier


def _load_input(feats: list[Feature]) -> tuple[pd.DataFrame | None, str]:
    names = [f.name for f in feats]
    with ui.card("batch_scoring_1"):
        a, b = st.columns([1.4, 1], gap="large")
        with a:
            up = st.file_uploader("Upload a CSV that follows the template", type="csv")
        with b:
            ui.card_title("1 · Get a file")
            st.download_button("Blank template", pd.DataFrame(columns=names).to_csv(index=False), "template.csv",
                               icon=":material/description:", use_container_width=True)
            if C.SAMPLE_PATH.exists():
                st.download_button("Sample: unseen test households", load_csv(C.SAMPLE_PATH).to_csv(index=False),
                                   "sample_unseen_data.csv", icon=":material/download:", use_container_width=True)
                use_sample = st.toggle("Use the bundled sample instead", key="use_sample")
            else:
                use_sample = False
    if up is not None:
        return pd.read_csv(up), up.name
    if use_sample:
        return load_csv(C.SAMPLE_PATH).copy(), C.SAMPLE_PATH.name
    return None, ""


def _evaluate(df: pd.DataFrame, lab: str, pred: np.ndarray, risk: np.ndarray) -> None:
    from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                                 recall_score, roc_auc_score)
    y_all = pd.to_numeric(df[lab], errors="coerce")
    ok = y_all.isin([0, 1, 2, 3]).values
    if ok.sum() == 0:
        return
    y, yp, rk = y_all[ok].astype(int).values, pred[ok], risk[ok]
    ui.section("Evaluation against true FLLEVEL", icon="✓", note=f"{ok.sum():,} labelled rows · unseen-data check")
    below = (y < 3).astype(int)
    auc = roc_auc_score(below, rk) if 0 < below.sum() < len(below) else np.nan
    ui.kpi_row([
        ui.kpi("Macro-F1", f"{f1_score(y, yp, average='macro', labels=[0, 1, 2, 3], zero_division=0):.3f}", spark=f1_score(y, yp, labels=[0, 1, 2, 3], average=None, zero_division=0), foot=
               "primary metric (equal weight per level)"),
        ui.kpi("Accuracy", f"{accuracy_score(y, yp):.3f}", "misleading alone: majority class ≈ 0.70"),
        ui.kpi("Weighted kappa", f"{cohen_kappa_score(y, yp, weights='quadratic'):.3f}", "agreement on ordered levels"),
        ui.kpi("AUC · below functional", "—" if np.isnan(auc) else f"{auc:.3f}", "calibrated risk vs truth"),
    ])
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1, ui.card("batch_scoring_2"):
        norm = st.toggle("Show row percentages", value=True, key="cm_norm")
        cm = confusion_matrix(y, yp, labels=[0, 1, 2, 3])
        z = cm / cm.sum(1, keepdims=True).clip(min=1) * 100 if norm else cm
        txt = [[f"{v:.0f}%" if norm else f"{v:,}" for v in r] for r in z]
        fig = go.Figure(go.Heatmap(z=z, x=C.LEVEL_SHORT, y=C.LEVEL_SHORT, text=txt, texttemplate="%{text}",
                                   colorscale=[[0, "#F4F7FF"], [0.5, C.BLUES[3]], [1, C.BLUES[1]]], showscale=False,
                                   hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>"))
        fig.update_layout(height=380, xaxis_title="Predicted", yaxis=dict(title="Actual", autorange="reversed"))
        ui.chart(fig, key="cm")
    with c2, ui.card("batch_scoring_3"):
        rec = recall_score(y, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
        f1s = f1_score(y, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
        per = pd.DataFrame({"Level": C.LEVELS, "n": [(y == k).sum() for k in range(4)],
                            "Recall": rec.round(3), "F1": f1s.round(3)})
        ui.card_title("Per-class results")
        ui.table(per, column_config={"Recall": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                                     "F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})


def render() -> None:
    ui.page_header("Batch Scoring", "Score many profiles at once: predictions, risk tiers and an area summary. "
                   "Include FLLEVEL to evaluate the model live on unseen data.", "RQ2 · Batch & validation",
                   chip="CSV in · CSV out")
    ui.callout(C.DISCLAIMER, "warn")
    try:
        bundle, feats = load_bundle(), load_schema()
    except Exception as e:  # noqa: BLE001
        ui.empty_state("Model artifacts not available", str(e))
        return

    df, src_name = _load_input(feats)
    if df is None:
        ui.empty_state("No file yet", "Upload a CSV or switch on the bundled sample to start.")
        return

    missing, unknown = validate_frame(df, feats)
    if missing:
        ui.callout(f"<b>{len(missing)} required column(s) missing:</b> {', '.join(missing[:20])}"
                   f"{' …' if len(missing) > 20 else ''}. Use the template headers.", "err")
        return
    if unknown:
        ui.callout("Some values are not valid codes and will be treated by the model as unseen categories: "
                   + ", ".join(f"<code>{k}</code> ({v})" for k, v in list(unknown.items())[:8]), "warn")

    lo, hi = st.session_state.get("tier_cuts", C.DEFAULT_TIER_CUTS)
    X = df[[f.name for f in feats]].copy()
    for f in feats:
        X[f.name] = X[f.name].map(coerce_code) if f.is_categorical else pd.to_numeric(X[f.name], errors="coerce")
    with st.spinner(f"Scoring {len(X):,} rows..."):
        probs, risk = predict(bundle, X)
    pred = predicted_level(bundle, probs)

    out = df.copy()
    for i, lvl in enumerate(C.LEVELS):
        out[f"p_{i}_{lvl}"] = probs[:, i].round(4)
    out["risk_below_functional"] = risk.round(4)
    out["risk_tier"] = tier(risk, lo, hi)
    out["predicted_level"] = pred
    out["predicted_label"] = [C.LEVELS[k] for k in pred]

    ui.callout(f"Scored <b>{len(out):,}</b> rows from <code>{src_name}</code>.", "ok")
    share = out["risk_tier"].value_counts(normalize=True)
    ui.kpi_row([
        ui.kpi("Mean risk", f"{risk.mean():.1%}", "vs national",
               delta=f"{(risk.mean() - C.NATIONAL_BELOW_FUNCTIONAL) * 100:+.1f} pts",
               trend="up" if risk.mean() > C.NATIONAL_BELOW_FUNCTIONAL else "down",
               spark=np.histogram(risk, bins=10, range=(0, 1))[0], help="Average calibrated risk"),
        ui.kpi("High tier", f"{share.get('High', 0):.1%}", help="Rows at or above the High cut-off", foot=f"≥ {hi:.0%} risk · {(out['risk_tier'] == 'High').sum():,} rows"),
        ui.kpi("Moderate tier", f"{share.get('Moderate', 0):.1%}", f"{lo:.0%}–{hi:.0%} risk"),
        ui.kpi("Predicted below functional", f"{(pred < 3).mean():.1%}", "after class decision multipliers"),
    ])

    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1, ui.card("batch_scoring_4"):
        ui.card_title("Risk tiers")
        counts = out["risk_tier"].value_counts().reindex(C.TIERS, fill_value=0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.65, sort=False,
                               marker=dict(colors=[C.TIER_COLORS[t] for t in counts.index], line=dict(width=0))))
        fig.update_layout(height=300, showlegend=True, legend=dict(orientation="h", y=-0.05),
                          annotations=[dict(text=f"<b>{len(out):,}</b><br>rows", showarrow=False,
                                            font=dict(size=16, color=C.PALETTE["text"]))])
        ui.chart(fig, key="donut")
    with c2, ui.card("batch_scoring_5"):
        ui.card_title("Risk distribution")
        fig = px.histogram(out, x="risk_below_functional", color="risk_tier", nbins=40,
                           category_orders={"risk_tier": C.TIERS}, color_discrete_map=C.TIER_COLORS)
        fig.update_traces(marker_line_width=0)
        fig.update_layout(height=300, bargap=0.05, xaxis=dict(title="Calibrated risk", tickformat=".0%"),
                          yaxis_title="Rows", legend_title="")
        ui.chart(fig, key="hist")

    area_cols = [c for c in df.columns if c.lower() in ("reg", "region", "prv", "province")]
    if area_cols:
        ui.section("Area summary", icon="⌖")
        a = st.segmented_control("Group by", area_cols, default=area_cols[0], key="area_by") or area_cols[0]
        feat = next((f for f in feats if f.name == a), None)
        summ = (out.groupby(a)
                .agg(Persons=("risk_below_functional", "size"), Mean_risk=("risk_below_functional", "mean"),
                     High_share=("risk_tier", lambda s: (s == "High").mean()),
                     Pred_below=("predicted_level", lambda s: (s < 3).mean()))
                .reset_index().sort_values("Mean_risk", ascending=False))
        summ.insert(0, "Area", [feat.display(coerce_code(v)) if feat else str(v) for v in summ[a]])
        ui.table(summ.drop(columns=[a]), column_config={
            "Mean_risk": st.column_config.ProgressColumn("Mean risk", min_value=0, max_value=1, format="%.3f"),
            "High_share": st.column_config.ProgressColumn("High tier share", min_value=0, max_value=1, format="%.3f"),
            "Pred_below": st.column_config.NumberColumn("Predicted below functional", format="%.3f")})

    lab = next((c for c in df.columns if c.lower() == C.LABEL_COLUMN), None)
    if lab is not None and df[lab].notna().any():
        _evaluate(df, lab, pred, risk)
    else:
        st.caption("No FLLEVEL column found, so only predictions are shown (no performance metrics).")

    ui.section("Scored rows", icon="☰")
    st.download_button("Download scored file", out.to_csv(index=False), "scored.csv", type="primary",
                       icon=":material/download:")
    st.dataframe(out.head(500), use_container_width=True, hide_index=True)
    if len(out) > 500:
        st.caption(f"Showing the first 500 of {len(out):,} rows; the download contains all of them.")
