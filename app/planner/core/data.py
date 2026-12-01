"""Cached loaders. The app reads only app/artifacts/ and reports/ (never raw microdata)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from . import config as C
from .schema import Feature, infer_schema, normalize_schema

if str(C.ROOT) not in sys.path:          # makes `src.export...` importable
    sys.path.insert(0, str(C.ROOT))


class ArtifactError(RuntimeError):
    """Raised when a required artifact is missing; message says how to regenerate it."""


@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    if not C.MODEL_PATH.exists():
        raise ArtifactError("app/artifacts/model.joblib not found. "
                            "Run `python -m src.export.export_app_artifacts`.")
    import src.export.export_app_artifacts  # noqa: F401  (classes needed to unpickle)
    return joblib.load(C.MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_schema() -> list[Feature]:
    if C.SCHEMA_PATH.exists():
        feats = normalize_schema(json.loads(C.SCHEMA_PATH.read_text(encoding="utf-8")))
        if feats:
            return feats
    if C.SAMPLE_PATH.exists():
        return infer_schema(load_csv(C.SAMPLE_PATH))
    raise ArtifactError("Neither feature_schema.json nor sample_unseen_data.csv found in app/artifacts/.")


@st.cache_data(show_spinner=False)
def load_geojson(level: str) -> dict | None:
    for folder in (C.ARTIFACTS, C.GEO_DIR):        # a file in artifacts/ overrides the bundled one
        for name in C.GEOJSON_CANDIDATES.get(level, []):
            p = folder / name
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
    return None


def find_tables(*patterns: str, folder: Path = C.TABLES) -> list[Path]:
    seen, out = set(), []
    for pat in patterns:
        for p in sorted(folder.glob(pat)):
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def find_table(keywords: tuple[str, ...], prefix: str = "rq2_") -> Path | None:
    """First table under reports/tables whose name starts with prefix and contains any keyword."""
    for p in find_tables(f"{prefix}*.csv"):
        if any(k in p.stem.lower() for k in keywords):
            return p
    return None


def bundle_meta(bundle, *keys, default=None):
    """Read optional metadata (model name, metrics...) from a dict-like bundle."""
    if isinstance(bundle, dict):
        for k in keys:
            if k in bundle:
                return bundle[k]
    for k in keys:
        if hasattr(bundle, k):
            return getattr(bundle, k)
    return default
