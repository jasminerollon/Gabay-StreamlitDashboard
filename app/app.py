"""Team Babylon - Functional Literacy Planner (Streamlit entry point).

Run from the repo root:   streamlit run app/app.py
Reads only app/artifacts/ and reports/ (never raw microdata).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from planner.components import ui  # noqa: E402
from planner.core import config as C  # noqa: E402
from planner.core.theme import apply_theme  # noqa: E402
from planner.views import batch_scoring, insights, model_card, priority_areas, risk_estimator  # noqa: E402

def _force_light_theme() -> None:
    """Apply the light theme from code, so the app looks right even if .streamlit/config.toml
    is missing or the OS/browser is in dark mode. config.toml (if present) still wins on restart."""
    from streamlit import config as st_config
    options = {
        "theme.base": "light", "theme.primaryColor": "#2F6BFF", "theme.backgroundColor": "#EEEEF1",
        "theme.secondaryBackgroundColor": "#FFFFFF", "theme.textColor": "#111114",
    }
    for key, value in options.items():
        try:
            if st_config.get_option(key) in (None, ""):
                st_config.set_option(key, value, where_defined="app/app.py")
        except Exception:  # option missing in this Streamlit version: CSS still covers it
            pass


_force_light_theme()
st.set_page_config(page_title="Gabay", page_icon=str(APP_DIR / "assets" / "logo.svg"),
                   layout="wide", initial_sidebar_state="expanded")
apply_theme()


def sidebar_settings() -> None:
    with st.sidebar:
        with st.expander("Risk tier cut-offs", icon=":material/tune:"):
            lo_default, hi_default = C.DEFAULT_TIER_CUTS
            lo, hi = st.slider("Moderate → High", 0.05, 0.95, (lo_default, hi_default), 0.05,
                               help="Risk = calibrated probability of being below functional literacy.")
            st.session_state["tier_cuts"] = (lo, hi)
            st.caption(f"Lower < {lo:.0%} ≤ Moderate < {hi:.0%} ≤ High. "
                       f"National base rate is {C.NATIONAL_BELOW_FUNCTIONAL:.1%}. Tiers are for prioritization only.")
        st.caption("PSA FLEMMS 2024 · ages 10–64  \nTeam Babylon · CSE 15 · Saint Louis University")


st.logo(str(APP_DIR / "assets" / "logo.svg"), size="large", icon_image=str(APP_DIR / "assets" / "icon.svg"))
nav = st.navigation({
    "Plan": [
        st.Page(priority_areas.render, title="Priority Areas", icon=":material/map:", default=True),
        st.Page(risk_estimator.render, title="Risk Estimator", icon=":material/person_search:", url_path="risk"),
        st.Page(batch_scoring.render, title="Batch Scoring", icon=":material/upload_file:", url_path="batch"),
    ],
    "Understand": [
        st.Page(model_card.render, title="Model Card", icon=":material/fact_check:", url_path="model-card"),
        st.Page(insights.render, title="Insights", icon=":material/insights:", url_path="insights"),
    ],
})
sidebar_settings()
nav.run()
