"""Global CSS and the Plotly template that give the dashboard its look.

Style: light, card-based dashboard (soft grey canvas, white rounded cards with soft
shadows, black pill buttons, blue data marks, green/red change chips).
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from .config import ICON_HEIGHT_PX, LOGO_ALIGN, LOGO_HEIGHT_PX, PALETTE as P, SERIES

INPUT_BORDER = "#3A3A44"
SHADOW = "0 1px 2px rgba(17,17,20,.04), 0 8px 24px rgba(17,17,20,.06)"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}}
.stApp {{ background: {P['bg']}; color: {P['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }}
h1, h2, h3, h4 {{ color: {P['text']}; letter-spacing: -.02em; }}

/* ---------- sidebar */
section[data-testid="stSidebar"] {{ background: {P['bg']}; border-right: 0; }}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{
  text-transform: uppercase; font-size: .72rem; letter-spacing: .06em; color: {P['muted']}; font-weight: 600;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
  border-radius: 999px; margin: 3px 0; padding: .55rem 1rem;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] span {{ color: {P['text']}; font-weight: 500; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.6); }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: {P['surface']} !important; box-shadow: {SHADOW}; }}
section[data-testid="stSidebar"] a[aria-current="page"] span {{ font-weight: 600; }}

/* ---------- page header */
.bb-header {{ display:flex; justify-content:space-between; align-items:center; gap:1rem; margin-bottom:1.2rem; }}
.bb-eyebrow {{ color:{P['muted']}; font-size:.85rem; font-weight:500; }}
.bb-title {{ font-size:2.1rem; font-weight:700; color:{P['text']}; margin:.1rem 0 .15rem; letter-spacing:-.03em; }}
.bb-sub {{ color:{P['muted']}; font-size:.95rem; max-width:820px; }}
.bb-actions {{ display:flex; gap:.5rem; align-items:center; }}
.bb-chip {{
  display:inline-flex; align-items:center; gap:.45rem; padding:.55rem 1rem; border-radius:999px;
  background:{P['surface']}; box-shadow:{SHADOW}; color:{P['text']}; font-size:.82rem; font-weight:500; white-space:nowrap;
}}
.bb-chip.dark {{ background:{P['ink']}; color:#fff; }}
.bb-dot {{ width:8px; height:8px; border-radius:50%; background:{P['good']}; }}

/* ---------- KPI cards */
.bb-kpi {{
  position:relative; border-radius:22px; padding:1.1rem 1.2rem; background:{P['surface']};
  box-shadow:{SHADOW}; min-height:188px; margin-bottom:1rem; display:flex; justify-content:space-between; gap:.6rem;
}}
.bb-kpi-label {{ color:{P['text']}; font-size:.9rem; font-weight:500; display:flex; align-items:center; gap:.35rem; }}
.bb-kpi-label i {{
  font-style:normal; display:inline-grid; place-items:center; width:15px; height:15px; border-radius:50%;
  border:1.4px solid {P['muted']}; color:{P['muted']}; font-size:.6rem; font-weight:700;
}}
.bb-kpi-value {{ color:{P['text']}; font-size:1.75rem; font-weight:700; letter-spacing:-.03em; margin:.55rem 0 .3rem; line-height:1.1; }}
.bb-kpi-foot {{ color:{P['muted']}; font-size:.78rem; display:flex; align-items:center; gap:.35rem; flex-wrap:wrap; }}
.bb-kpi-spark {{ align-self:flex-end; flex-shrink:0; }}
.bb-delta {{ display:inline-flex; align-items:center; gap:.25rem; font-weight:600; font-size:.78rem; }}
.bb-delta b {{
  display:inline-grid; place-items:center; width:15px; height:15px; border-radius:50%; color:#fff; font-size:.55rem;
}}
.bb-delta.up {{ color:{P['bad']}; }}   .bb-delta.up b {{ background:{P['bad']}; }}
.bb-delta.down {{ color:{P['good']}; }} .bb-delta.down b {{ background:{P['good']}; }}
.bb-delta.flat {{ color:{P['muted']}; }} .bb-delta.flat b {{ background:{P['muted']}; }}

/* ---------- panel titles */
.bb-section {{ font-size:1.1rem; font-weight:600; color:{P['text']}; margin:1.3rem 0 .6rem; display:flex; align-items:center; gap:.55rem; }}
.bb-section .ico {{
  width:30px; height:30px; border-radius:10px; display:grid; place-items:center; background:#E8EFFF; color:{P['accent']}; font-size:.95rem;
}}
.bb-section small {{ color:{P['muted']}; font-weight:400; font-size:.82rem; }}
.bb-card-title {{ font-size:1.02rem; font-weight:600; color:{P['text']}; margin-bottom:.2rem; }}

/* ---------- callouts (alert rows) */
.bb-callout {{
  border-radius:18px; padding:.8rem 1rem; margin:.2rem 0 1rem; font-size:.88rem; line-height:1.45;
  background:{P['surface']}; box-shadow:{SHADOW}; display:flex; gap:.75rem; align-items:center; color:{P['text']};
}}
.bb-callout .badge {{
  flex-shrink:0; width:28px; height:28px; border-radius:50%; display:grid; place-items:center; color:#fff; font-weight:700; font-size:.8rem;
}}
.bb-callout.info .badge {{ background:{P['accent']}; }}
.bb-callout.warn .badge {{ background:{P['warn']}; }}
.bb-callout.ok .badge   {{ background:{P['good']}; }}
.bb-callout.err .badge  {{ background:{P['bad']}; }}

.bb-badge {{ display:inline-block; padding:.28rem .8rem; border-radius:999px; font-weight:600; font-size:.8rem; }}

.bb-reason {{
  display:flex; justify-content:space-between; align-items:center; gap:1rem;
  padding:.85rem 1.1rem; border-radius:18px; background:{P['surface']}; box-shadow:{SHADOW}; margin-bottom:.6rem;
}}
.bb-reason .left {{ display:flex; align-items:center; gap:.8rem; }}
.bb-reason .badge {{ width:30px; height:30px; border-radius:50%; display:grid; place-items:center; color:#fff; font-weight:700; }}
.bb-reason b {{ color:{P['text']}; }}
.bb-reason span {{ color:{P['muted']}; font-size:.85rem; }}

.bb-empty {{
  border-radius:22px; padding:2.2rem; text-align:center; color:{P['muted']}; background:{P['surface']}; box-shadow:{SHADOW};
}}

/* ---------- native widgets */
div[class*="st-key-bbcard_"], div[data-testid="stForm"] {{
  padding:1.1rem 1.2rem !important;
  background:{P['surface']} !important; border:0 !important; border-radius:24px !important; box-shadow:{SHADOW};
}}
div[data-testid="stExpander"] details {{ background:{P['surface']}; border:0; border-radius:18px; box-shadow:{SHADOW}; }}
div[data-testid="stDataFrame"] {{ border-radius:16px; overflow:hidden; }}
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
  background:{P['ink']} !important; color:#fff !important; border:0 !important; border-radius:999px !important;
  font-weight:600 !important; padding:.6rem 1.4rem !important;
}}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{ background:#2A2A30 !important; }}
button[data-testid="stBaseButton-secondary"] {{
  border-radius:999px !important; background:{P['surface']} !important; border:1px solid {P['border']} !important;
}}
div[data-testid="stFileUploaderDropzone"] {{ background:{P['surface_2']}; border:1.5px dashed #C9CAD3; border-radius:18px; }}
div[data-baseweb="select"] > div, div[data-testid="stNumberInputContainer"] {{ border-radius:12px !important; }}
#MainMenu, footer {{ visibility:hidden; }}

/* ---------- widgets: readable in light AND dark Streamlit mode (selectors for Streamlit 1.4x-1.6x) */
:root, .stApp {{ color-scheme: light; }}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp strong, .stApp summary, .stApp summary *,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *, [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] *, [data-testid="stCheckbox"] *, [data-testid="stSlider"] *,
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label
{{ color:{P['text']} !important; }}
[data-testid="stWidgetLabel"] p {{ font-weight:500 !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, .stApp small {{ color:{P['muted']} !important; }}

/* inputs: white box, dark border, dark text */
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"],
[data-testid="stTextInputRootElement"], [data-testid="stDateInputField"], .stApp textarea {{
  background:{P['surface']} !important; border:1.5px solid {INPUT_BORDER} !important; border-radius:12px !important;
  box-shadow:none !important;
}}
[data-testid="stSelectbox"] [role="group"] *, [data-testid="stMultiSelect"] [role="group"] *,
div[data-baseweb="select"] *, [data-testid="stNumberInputContainer"] *, [data-testid="stTextInputRootElement"] *,
.stApp input, .stApp textarea {{
  background-color:transparent !important; color:{P['text']} !important;
  border-color:transparent !important;
}}
[data-testid="stSelectbox"] [role="group"]:focus-within, [data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within {{ border-color:{P['accent']} !important; }}
.stApp input::placeholder {{ color:{P['muted']} !important; }}

/* dropdown lists */
[role="listbox"], [role="listbox"] *, [role="option"], div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li,
div[data-baseweb="popover"] li * {{ background-color:{P['surface']} !important; color:{P['text']} !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"][data-focused="true"],
div[data-baseweb="popover"] li:hover {{ background-color:#E8EFFF !important; }}
div[data-baseweb="tag"] {{ background:#E8EFFF !important; }}

/* tabs: outlined pills; selected = blue */
[data-testid="stTabs"] [role="tablist"] {{ gap:.45rem; border:0 !important; box-shadow:none !important; flex-wrap:wrap; }}
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTab"]::before, [data-testid="stTab"]::after {{ display:none !important; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display:none !important; }}
[data-testid="stTab"], .stTabs [data-baseweb="tab"] {{
  background:{P['surface']} !important; border:1.5px solid {P['border']} !important; border-radius:999px !important;
  padding:.45rem 1.05rem !important; box-shadow:none !important; margin:0 0 .6rem 0 !important; height:auto !important;
}}
[data-testid="stTab"] *, .stTabs [data-baseweb="tab"] * {{ color:{P['text']} !important; }}
[data-testid="stTab"]:hover {{ border-color:{P['accent_2']} !important; }}
[data-testid="stTab"][aria-selected="true"], .stTabs [data-baseweb="tab"][aria-selected="true"] {{
  background:{P['accent']} !important; border-color:{P['accent']} !important;
}}
[data-testid="stTab"][aria-selected="true"] *, .stTabs [data-baseweb="tab"][aria-selected="true"] * {{ color:#fff !important; }}

/* segmented control (Rate / Headcount): selected = blue */
button[data-variant="segmented_control"] {{
  background:{P['surface']} !important; border:1.5px solid {P['border']} !important;
}}
button[data-variant="segmented_control"] * , button[data-variant="segmented_control"] {{ color:{P['text']} !important; }}
button[data-variant="segmented_control"][aria-checked="true"] {{ background:{P['accent']} !important; border-color:{P['accent']} !important; }}
button[data-variant="segmented_control"][aria-checked="true"], button[data-variant="segmented_control"][aria-checked="true"] * {{ color:#fff !important; }}
[data-testid="stBaseButton-segmented_control"] {{
  background:{P['surface']} !important; border:1.5px solid {P['border']} !important;
}}
[data-testid="stBaseButton-segmented_control"] * {{ color:{P['text']} !important; }}
[data-testid="stBaseButton-segmented_controlActive"] {{ background:{P['accent']} !important; border:1.5px solid {P['accent']} !important; }}
[data-testid="stBaseButton-segmented_controlActive"] * {{ color:#fff !important; }}

/* file uploader, toggles, secondary buttons */
[data-testid="stFileUploaderDropzone"] {{ background:{P['surface']} !important; border:1.5px dashed {INPUT_BORDER} !important; }}
[data-testid="stFileUploaderDropzone"] * {{ color:{P['text']} !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:{P['surface_2']} !important; border:1px solid {P['border']} !important; }}
button[data-testid="stBaseButton-secondary"] {{ background:{P['surface']} !important; border:1.5px solid {P['border']} !important; }}
button[data-testid="stBaseButton-secondary"] * {{ color:{P['text']} !important; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] details {{ background:{P['surface']} !important; }}

/* no sliding underline under the selected tab (2px indicator bar inside the tab) */
[data-testid="stTab"] > div[data-rac], [data-testid="stTab"]::after, [data-baseweb="tab-highlight"] {{
  display:none !important; transition:none !important;
}}
[data-testid="stTab"] {{ transition:background-color .15s ease, border-color .15s ease !important; }}

/* logo size */
img[data-testid="stSidebarLogo"] {{ height:{LOGO_HEIGHT_PX}px !important; max-height:none !important; width:auto !important; max-width:100% !important; }}
img[data-testid="stHeaderLogo"] {{ height:{ICON_HEIGHT_PX}px !important; max-height:none !important; width:auto !important; }}
[data-testid="stSidebarHeader"] {{
  position:relative; height:auto !important; min-height:{LOGO_HEIGHT_PX + 24}px; padding:.8rem 0 .6rem !important;
  align-items:center; justify-content:{LOGO_ALIGN} !important;
}}
[data-testid="stSidebarHeader"] > div:first-child {{ flex:1; display:flex; justify-content:{LOGO_ALIGN}; }}
[data-testid="stSidebarCollapseButton"] {{ position:absolute !important; top:.4rem; right:0; z-index:2; }}

/* white-on-dark exceptions must come last */
button[data-testid="stBaseButton-primary"] *, button[data-testid="stBaseButton-primaryFormSubmit"] *,
.bb-chip.dark, .bb-callout .badge, .bb-reason .badge, .bb-delta b {{ color:#fff !important; }}
</style>
"""


def _register_plotly_template() -> None:
    grid = "rgba(17,17,20,.08)"
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Inter, Segoe UI, sans-serif", color=P["text"], size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        xaxis=dict(automargin=True, gridcolor=grid, griddash="dash", zeroline=False, linecolor="rgba(0,0,0,0)",
                   tickfont=dict(color=P["muted"]), title_font=dict(color=P["muted"])),
        yaxis=dict(automargin=True, gridcolor=grid, griddash="dash", zeroline=False, linecolor="rgba(0,0,0,0)",
                   tickfont=dict(color=P["muted"]), title_font=dict(color=P["muted"])),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=P["muted"])),
        hoverlabel=dict(bgcolor=P["surface"], bordercolor=P["border"], font=dict(color=P["text"])),
        margin=dict(l=10, r=10, t=30, b=10),
        bargap=0.3,
    )
    pio.templates["babylon"] = t
    pio.templates.default = "babylon"


def apply_theme() -> None:
    """Inject CSS and set the default Plotly template. Call once per run."""
    _register_plotly_template()
    st.markdown(_CSS, unsafe_allow_html=True)
