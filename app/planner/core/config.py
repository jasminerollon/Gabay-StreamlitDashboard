"""Paths, constants and the design palette shared by every page."""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------- paths
APP_DIR = Path(__file__).resolve().parents[2]          # .../app
ROOT = APP_DIR.parent                                   # repo root
ARTIFACTS = APP_DIR / "artifacts"
GEO_DIR = APP_DIR / "assets" / "geo"                   # bundled PH boundaries (scripts/build_ph_boundaries.py)
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

MODEL_PATH = ARTIFACTS / "model.joblib"
SCHEMA_PATH = ARTIFACTS / "feature_schema.json"
AREA_PATH = ARTIFACTS / "area_estimates.csv"
SAMPLE_PATH = ARTIFACTS / "sample_unseen_data.csv"
GEOJSON_CANDIDATES = {
    "region": ["ph_regions.geojson", "regions.geojson", "ph_region.geojson"],
    "province": ["ph_provinces.geojson", "provinces.geojson", "ph_province.geojson"],
}

# ----------------------------------------------------------------- domain
LEVELS = ["Illiterate", "Low-literate", "Basic, not functional", "Functional"]
LEVEL_SHORT = ["Illiterate", "Low-lit.", "Basic", "Functional"]
LABEL_COLUMN = "fllevel"            # matched case-insensitively
UNKNOWN = "Unknown / leave blank"

NATIONAL_BELOW_FUNCTIONAL = 0.292   # PSA 2024 FLEMMS, weighted (paper, Table "Overall Distribution")
AUC_RANGE = "0.70-0.76"
DEFAULT_TIER_CUTS = (0.25, 0.50)    # Moderate from, High from
TIERS = ["Lower", "Moderate", "High"]

DISCLAIMER = ("Prioritization score, not a diagnosis. Model discrimination is moderate "
              f"(AUC about {AUC_RANGE}); do not use it to label or make decisions about individuals.")

# ----------------------------------------------------------------- branding
LOGO_HEIGHT_PX = 96          # sidebar logo height (Streamlit caps st.logo at 32px; CSS overrides it)
LOGO_ALIGN = "center"        # "center" or "flex-start" (left) inside the sidebar
ICON_HEIGHT_PX = 40          # logo shown when the sidebar is collapsed

# ----------------------------------------------------------------- design tokens
# Light "Syncra-style" look: soft grey canvas, white cards, black pills, blue data marks.
PALETTE = {
    "bg": "#EEEEF1",
    "surface": "#FFFFFF",
    "surface_2": "#F6F6F8",
    "border": "#E4E4EA",
    "text": "#111114",
    "muted": "#6E6E7A",
    "ink": "#111114",          # black pills / primary buttons
    "accent": "#2F6BFF",       # primary blue
    "accent_2": "#7FA6FF",
    "accent_3": "#0B2A8A",     # deep navy
    "good": "#1FB26B",
    "warn": "#FF9A3C",
    "bad": "#F0484E",
}
BLUES = ["#0B2A8A", "#1D4ED8", "#2F6BFF", "#7FA6FF", "#C9D8FF"]
LEVEL_COLORS = ["#0B2A8A", "#1D4ED8", "#7FA6FF", "#C9D8FF"]   # darkest = most concern
TIER_COLORS = {"Lower": PALETTE["good"], "Moderate": PALETTE["warn"], "High": PALETTE["bad"]}
SERIES = ["#2F6BFF", "#111114", "#7FA6FF", "#0B2A8A", "#A1A1AA", "#1FB26B", "#FF9A3C", "#F0484E"]
