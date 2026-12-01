"""Model Card: data, intended use, overall/per-class/subgroup performance and limitations."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ..components import ui
from ..core import config as C
from ..core.data import bundle_meta, find_table, find_tables, load_bundle, load_csv

SECTIONS: list[tuple[str, str, tuple[str, ...], str]] = [
    # tab label, icon, filename keywords, note
    ("Model comparison", ":material/leaderboard:", ("compar", "test_metric", "model_metric", "overall", "leaderboard"),
     "Test-set macro-F1 (primary), per-class recall, macro AUC and weighted kappa, with household bootstrap CIs."),
    ("Per-class", ":material/stacked_bar_chart:", ("per_class", "perclass", "class_report", "by_class"),
     "Precision, recall and F1 for each literacy level."),
    ("Calibration", ":material/tune:", ("calib", "brier", "ece"),
     "Isotonic calibration of below-functional risk: Brier score and expected calibration error."),
    ("Subgroups", ":material/groups:", ("subgroup",),
     "Performance by sex, urban/rural and region (groups with at least 300 test persons)."),
    ("Province hold-out", ":material/public:", ("province", "holdout", "hold_out"),
     "Generalization to provinces never seen in training (~15% of provinces withheld)."),
    ("Feature sets", ":material/layers:", ("ablation", "feature_set", "featureset"),
     "Contribution of economic (B) and digital (C) variables over Set A, paired bootstrap differences."),
    ("SHAP", ":material/psychology:", ("shap", "importance"),
     "Mean |SHAP| by variable, and the basic-vs-functional boundary model."),
]


def _overview(bundle) -> None:
    name = bundle_meta(bundle, "model_name", "name", default="Selected model (highest validation macro-F1)")
    c1, c2 = st.columns(2, gap="large")
    with c1, ui.card("model_card_1"):
        st.markdown(f"""
#### Model
**{name}**, four-class classifier trained on feature set C (50 variables).
Output: four calibrated class probabilities, a below-functional risk (isotonic), and a priority tier.
Class decision multipliers for levels 0–2 were tuned on validation macro-F1.

#### Data
PSA **2024 FLEMMS** public-use files (RTF1, RTF2, RTF3, MEMBER). Persons aged 10–64 with a valid
literacy level (**n = 468,643**). Household-grouped 70/15/15 split (seed 42) plus a ~15% province hold-out.
Weighted national split: 3.8% / 3.1% / 22.3% / **70.8% functional** (matches PSA).
""")
    with c2, ui.card("model_card_2"):
        st.markdown("""
#### Intended use
Prioritizing **areas and groups** for follow-up literacy assessment by ALS, DepEd and LGU planners.

#### Not intended for
- Diagnosing or labelling individuals, or decisions about a specific person
- Causal “what-if” claims (no intervention sliders by design)
- Periods other than 2024, or ages outside 10–64
""")


def _section(keywords: tuple[str, ...], note: str, key: str) -> None:
    st.caption(note)
    p = find_table(keywords)
    if p is None:
        ui.callout(f"No table matching <code>rq2_*{keywords[0]}*.csv</code> in <code>reports/tables/</code>. "
                   "Run notebooks 04–05 to generate it.", "info")
        return
    d = load_csv(p)
    st.caption(f"Source: `reports/tables/{p.name}`")
    text_cols = [c for c in d.columns if d[c].dtype == object]
    if key == "Subgroups" and text_cols and d[text_cols[0]].nunique() <= 12 and len(d) > 12:
        grp = st.segmented_control("Subgroup type", sorted(d[text_cols[0]].dropna().unique()), key="sg_type")
        if grp:
            d = d[d[text_cols[0]] == grp].drop(columns=text_cols[0])
    ui.table(d.round(4))
    ui.auto_bar(d, key=key)


def render() -> None:
    ui.page_header("Model Card", "What the model is, how it was validated, how well it performs and where it "
                   "should not be used.", "Documentation · transparency", chip=f"AUC ≈ {C.AUC_RANGE}")
    try:
        bundle = load_bundle()
    except Exception:  # noqa: BLE001 - the card should still render without the model
        bundle = None
    metrics = bundle_meta(bundle, "metrics", "test_metrics", default=None) if bundle is not None else None
    if isinstance(metrics, dict):
        fmt = lambda k: f"{metrics[k]:.3f}" if isinstance(metrics.get(k), (int, float)) else "—"  # noqa: E731
        ui.kpi_row([ui.kpi("Macro-F1 (test)", fmt("macro_f1")),
                    ui.kpi("Macro AUC", fmt("macro_auc")),
                    ui.kpi("Weighted kappa", fmt("kappa")),
                    ui.kpi("Brier (risk)", fmt("brier"))])

    tabs = st.tabs([":material/info: Overview"] + [f"{icon} {label}" for label, icon, _, _ in SECTIONS]
                   + [":material/warning: Limitations", ":material/folder_open: All results"])
    with tabs[0]:
        _overview(bundle)
    for tab, (label, _, keys, note) in zip(tabs[1:], SECTIONS):
        with tab:
            _section(keys, note, label)
    with tabs[-2]:
        st.markdown("""
- **Associations only.** Cross-sectional data; the model cannot say what would change literacy.
- **Missing context.** The survey lacks school quality, learning environment and language background, so
  discrimination is moderate (AUC about 0.70–0.76) and errors are concentrated at the basic-vs-functional boundary.
- **Wealth is a proxy.** Asset-based PCA index, not income.
- **Wide provincial intervals.** Median about ±4 points; many provincial ranks are statistically indistinguishable.
- **Uneven performance.** Results vary by subgroup and drop for provinces unseen in training.
- **2024 only**, ages 10–64.
""")
    with tabs[-1]:
        files = find_tables("rq2_*.csv")
        if files:
            pick = st.selectbox("Result table", [p.name for p in files])
            ui.table(load_csv(C.TABLES / pick))
        imgs = sorted(Path(p) for p in C.FIGURES.glob("rq2_*.png"))
        if imgs:
            chosen = st.multiselect("Figures", [i.name for i in imgs], default=[i.name for i in imgs[:2]])
            cols = st.columns(2)
            for i, name in enumerate(chosen):
                cols[i % 2].image(str(C.FIGURES / name), caption=name, use_container_width=True)
        if not files and not imgs:
            ui.empty_state("No RQ2 outputs found", "Expected <code>reports/tables/rq2_*.csv</code> and "
                           "<code>reports/figures/rq2_*.png</code>.")
